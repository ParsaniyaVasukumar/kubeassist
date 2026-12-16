# Deploying KubeAssist (free): GitHub + Hugging Face Spaces

The container serves the web UI and the API on one port (7860). It uses the portable array index (no Chroma), the
small MiniLM reranker (fast on a 2-vCPU free CPU), and your Groq key from a Space secret.

## 1. Export the index (once, and again whenever you re-ingest)
```powershell
python -m src.cli export-index          # writes data/index/embeddings.npy and chunks.jsonl.gz (about 28 MB)
```

## 2. Check that the portable index and the small reranker still meet your quality bar (free, about 10 minutes)
```powershell
$env:INDEX_BACKEND="array"; $env:RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"
python -m evals.run_eval --system reranked_cap2 --retrieval-only --name gate_check
python -m evals.check_gate gate_check --min hit_rate=0.88 --min mrr=0.75
Remove-Item Env:INDEX_BACKEND, Env:RERANK_MODEL
```
Earlier MiniLM runs gave hit rate 0.919 and MRR 0.798, so both lines should print PASS. The same numbers are the
thresholds in `.github/workflows/retrieval-gate.yml`; if yours differ, adjust them there (keep roughly a 3-question margin).

## 3. Try the exact deployment configuration locally
```powershell
$env:INDEX_BACKEND="array"; $env:RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"
uvicorn src.api.app:create_app --factory --port 8000
```
Open http://127.0.0.1:8000, ask a question, and open "How this answer was made" to see the search time.
(Optional, if you have Docker Desktop: `docker build -t kubeassist .` then
`docker run -p 7860:7860 -e GROQ_API_KEY=... -e GROQ_MODEL=openai/gpt-oss-20b kubeassist`.)

## 4. GitHub
```powershell
git lfs install
git add -A
git commit -m "KubeAssist: agentic RAG for Kubernetes docs"
git branch -M main
git remote add origin https://github.com/<you>/kubeassist.git
git push -u origin main
```
`.gitattributes` already sends `data/index/*` through Git LFS. The CI workflow runs lint and tests on every push.
The retrieval gate runs when retrieval code or the index changes.

## 5. Hugging Face Space
1. Create a free account and an access token with **write** permission (Settings, Access Tokens).
2. New Space: SDK **Docker**, hardware **CPU basic (free)**, visibility public.
3. Put this block at the very top of `README.md` (above the title), commit it:
```
---
title: KubeAssist
emoji: ☸️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```
4. Space, Settings, Variables and secrets:
   - Secret `GROQ_API_KEY` = your Groq key
   - Variable `GROQ_MODEL` = `openai/gpt-oss-20b`
   - Variable `RATE_LIMIT_PER_MIN` = `6` (protects your daily token quota from a single visitor)
5. Push the same repository to the Space (use the token as the password):
```powershell
git remote add space https://huggingface.co/spaces/<you>/kubeassist
git push space main
```
6. Watch the build in the Space's Logs tab (10 to 20 minutes the first time). When it says Running, open the URL.

## Things to know
- **Your Groq quota is the real limit.** The free tier allowed 200,000 tokens per day on this model; one answer uses about
  2,000 to 3,000. When it runs out, visitors see "temporarily unavailable". Check `/stats` on the Space for usage.
- **Free Spaces sleep when idle.** The first visit after a quiet period takes a minute to wake it.
- **The log database is not persistent** (free Spaces reset their disk on restart), so `/stats` counts start over.
- **The retrieval gate checks retrieval only.** Correctness and faithfulness are judged by an LLM and cost API tokens,
  so they are run by hand with `python -m evals.run_eval` (see the README).
