import json
from pathlib import Path

p = Path("evals/eval_set.json")
items = json.loads(p.read_text(encoding="utf-8"))
by_id = {i["id"]: i for i in items}


def add(qid, *paths):
    for x in paths:
        if x not in by_id[qid]["expected_sources"]:
            by_id[qid]["expected_sources"].append(x)


add("q023", "tasks/debug/debug-application/debug-running-pod.md")
add("q028", "tasks/debug/debug-application/debug-running-pod.md",
    "reference/kubectl/generated/kubectl_logs/_index.md")
add("q044", "tasks/configure-pod-container/assign-cpu-resource.md",
    "tasks/configure-pod-container/assign-memory-resource.md")

by_id["q040"]["reference_answer"] = (
    "The kubelet does not use the QoS class to decide eviction order. It ranks Pods by whether "
    "their usage exceeds their requests, then by Pod priority, then by usage relative to requests. "
    "BestEffort or Burstable Pods exceeding their requests are evicted first; Guaranteed Pods and "
    "Burstable Pods using less than their requests are evicted last. QoS class only gives a rough "
    "estimate of the likely order."
)

p.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
print("Updated q023, q028, q040, q044")
