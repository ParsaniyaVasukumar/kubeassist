"""Tiny client for the running API.

  python scripts/try_api.py "How do I keep Pods off one node?"            # JSON answer
  python scripts/try_api.py "How do I keep Pods off one node?" --stream   # watch tokens arrive
"""
import argparse
import json
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--stream", action="store_true")
ap.add_argument("--url", default="http://127.0.0.1:8000")
args = ap.parse_args()
body = {"question": args.question}

if not args.stream:
    r = httpx.post(f"{args.url}/ask", json={**body, "include_trace": True}, timeout=120)
    print(r.status_code)
    print(json.dumps(r.json(), indent=2, ensure_ascii=False))
else:
    t0, first = time.perf_counter(), None
    with httpx.stream("POST", f"{args.url}/ask/stream", json=body, timeout=120) as r:
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "token":
                    if first is None:
                        first = time.perf_counter() - t0
                    print(data, end="", flush=True)
                elif event == "status":
                    print(f"[{data['stage']}...] t={time.perf_counter() - t0:.1f}s")
                elif event == "meta":
                    print("sources:", [s["source"] for s in data["sources"]], "\n")
                elif event in ("done", "error", "replace"):
                    print(f"\n\n[{event}] {json.dumps(data)[:300]}")
    print(f"\nfirst token after {first:.1f}s, total {time.perf_counter() - t0:.1f}s" if first else "")
