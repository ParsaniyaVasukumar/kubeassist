# KubeAssist

**An agentic RAG assistant that answers Kubernetes questions from the official docs, with cited sources, guardrails, and an evaluation suite that measures every change.**

**Demo:** the short GIF below shows it running. There is no public link: hosting a Docker app on Hugging Face Spaces now requires a paid plan, so the project runs locally with one Docker command (see [Run it](#run-it)).

![demo](docs/demo.gif)

## What it does

- Answers questions about Kubernetes using only retrieved documentation, and cites the passages it used.
- Says "I don't know based on the documentation" when the docs do not contain the answer, and declines off-topic questions.
- Checks a pasted YAML manifest for structural mistakes before answering.
- Does arithmetic with a safe calculator (for example, total CPU for N Pods).
- Redacts secrets and personal data before anything reaches the model, the cache, or the logs.
- Streams answers to a web UI that shows the sources and an expandable "how this answer was made" panel.

## Architecture

```mermaid
flowchart LR
    U[Web UI] --> API[FastAPI]
    API --> G[Guardrails: PII redaction + injection check]
    G --> C{Cache}
    C -- miss --> A[LangGraph agent]
    subgraph Agent
      R[Route: intent + query rewrite] --> RT[Retrieve: dense + BM25 + RRF + reranker]
      RT --> GR{Grade by reranker score}
      GR -- weak --> RW[Rewrite query] --> RT
      GR -- ok --> GEN[Generate with citations]
      R -- manifest / calculate --> T[Tools: YAML validator, calculator]
      T --> RT
    end
    A --> O[Output guard] --> API
    API --> L[(SQLite log: latency, tokens, cost)]
    I[Ingestion: loader, chunker, embedder] --> X[(Vector index + BM25)]
    RT --- X
```

## Results

All numbers come from the 87-question evaluation set in `evals/eval_set.json` (50 lookup, 12 multi-document, 12 YAML, 13 unanswerable questions, written by hand). Retrieval metrics need no LLM calls; the LLM metrics use an LLM judge.

### Retrieval ablation (hit rate = a correct source page is in the top 5; MRR = how high it ranks)

| System | Hit rate | MRR | Latency / query |
|---|---|---|---|
| Dense only (bge-small-en-v1.5) | 0.892 | 0.744 | 0.15 s |
| BM25 only | 0.851 | 0.677 | 0.04 s |
| Hybrid (dense + BM25, reciprocal rank fusion) | 0.878 | 0.742 | 0.12 s |
| Hybrid + cross-encoder reranker | 0.932 | 0.802 | 6.8 s |
| + at most 2 chunks per page | **0.959** | 0.811 | 6.5 s |
| Dense + reranker, no BM25 | 0.946 | **0.813** | 6.6 s |
| Reranker over top 15 instead of 20 | **0.959** | 0.812 | 5.5 s |
| Agent (query rewriting) | 0.946 | 0.791 | 7.2 s |

Latencies were measured on a laptop CPU with the larger `bge-reranker-base` reranker. The Docker image uses the smaller MiniLM reranker, which scored 0.919 hit rate and 0.798 MRR at about 1.1 s per query.

What the table shows:

- Agentic query rewriting did not improve retrieval either (0.946 vs 0.959 for the plain reranked pipeline).
- The reranker is the biggest single gain (+5 points hit rate over hybrid), and limiting each page to 2 chunks adds about 3 more because it stops one long page from filling every slot.
- BM25 alone is the weakest system, and hybrid fusion only roughly matches dense search. BM25 adds about one question on top of dense + reranker (0.959 vs 0.946), so its value here is small.
- Reranking only the top 15 candidates keeps the same quality and is about 15% faster.

### End-to-end answer quality (LLM judge)

| System | Questions | Correctness | Faithfulness | False "I don't know" | Correct refusals |
|---|---|---|---|---|---|
| Plain RAG (dense baseline) | 87 | 0.919 | 0.943 | 0.054 | 13 / 13 |
| Agent | 87 | 0.919 | 0.949 | 0.068 | 13 / 13 |

The agent averages 15.6 s per question against about 8 s for plain RAG in these runs.

**Finding: agentic query rewriting did not measurably improve answer quality.** Compared question by question on all 87 questions, the two systems are effectively tied:

| Metric | Agent better | Agent worse | Same |
|---|---|---|---|
| Source hit | 5 | 2 | 67 |
| Correctness | 4 | 3 | 67 |
| Faithfulness | 5 | 5 | 58 |

Both systems refuse all 13 unanswerable questions correctly. The clearest measured gains in this project are in retrieval (hybrid search, reranking, the per-page cap); the end-to-end effect of those retrieval changes on answer quality was not measured separately. The agent's remaining value is tool routing (manifest validator, calculator) and off-topic handling, which this evaluation set measures only lightly.

### Cost and latency of the Docker service

| Measure | Value |
|---|---|
| LLM calls per question | 2 (route + answer); a third only if the weak-retrieval retry is enabled (off by default) |
| Tokens per answer | about 2,000 (1,640 prompt + 320 completion, averaged over 12 answers) |
| Estimated cost per answer | about $0.0004 at list prices; the free tier costs nothing |
| End-to-end latency (p50 / p95) | 3.2 s / 3.8 s (12 questions, Docker image with the MiniLM reranker; average split: route 0.8 s, search and rerank 1.4 s, generation 1.0 s) |

## Key decisions and trade-offs

- **Hybrid retrieval with a reranker.** Dense search finds paraphrases, BM25 finds exact field names such as `periodSeconds`, and the cross-encoder fixes the ordering. Candidates are capped (rerank the top 20) because the reranker is slow on CPU.
- **Small reranker in the Docker image.** The MiniLM cross-encoder is several times faster on a 2-vCPU CPU, but it is less accurate: hit rate 0.919 against 0.959 for `bge-reranker-base` (MRR 0.798 against 0.811) in my retrieval tests.
- **Portable numpy index for deployment.** About 16k chunks fit in a 28 MB file and brute-force search takes about a millisecond, so the container needs no vector database.
- **The grading step uses the reranker score, not an LLM.** It costs no tokens. When enabled, a weak score triggers one query rewrite before the agent answers or refuses. It is **off by default** (`RELEVANCE_THRESHOLD` is empty) because reranker scores are specific to each model and a threshold set without calibration caused false refusals, so in the default setup the agent does one query rewrite, retrieves once and answers.
- **No web search tool, on purpose.** It would answer questions the docs cannot, which breaks the "I don't know" behavior that the evaluation measures.
- **Regex redaction instead of Presidio.** Presidio needs a roughly 500 MB model and flags Kubernetes words such as "Pod" as organisations. The patterns cover API keys, JWTs, private keys, `Secret` manifest values, emails, Indian phone / Aadhaar / PAN numbers and Luhn-valid card numbers.
- **SQLite request log instead of Langfuse.** Self-hosting Langfuse is too heavy for a small single-container demo, so latency, tokens and estimated cost go to SQLite and are summarised at `/stats`.
- **Chunking.** Markdown-aware splitting (headings first, then 800 characters with 100 overlap). 800 was chosen without a chunk-size sweep; that experiment is left for future work.

## Safety

- **Redaction happens first**, so secrets never reach the model, the cache or the log.
- **Prompt-injection check** is a weighted pattern list. It stops common attacks but can be rephrased around. The stronger protection is architectural: the only tools are a calculator and an offline validator with no side effects, answers come from retrieved text, and client-supplied chat history is treated as untrusted.
- **Output guard** replaces answers that quote the system prompt and strips credential-shaped strings. For streamed answers the guard runs after the tokens are sent, so the server sends a `replace` event and the UI overwrites the text.
- **Operations:** per-IP rate limit, TTL answer cache, a cap on concurrent answers, models loaded at startup.

## Known limitations and failure cases

- **Retrieval misses.** The best plain pipeline misses a correct page in the top 5 for about 4% of answerable questions, and the agent for about 7% (hit rate 0.932 in its full run). Examples from the agent run: "What are the Pod Security Standards levels?" (lost its correct page after the agent rewrote the query), "What is the maximum length of a label value?" and "How do I set CPU and memory requests and limits in YAML?".
- **False refusals (the agent's main weakness).** The agent says "I don't know" more often than plain RAG (6.8% of answerable questions against 5.4%), in each case after weak or partial retrieval. The query rewriter can drop details: for the DNS name of a Pod with IP 172.17.0.3 it searched only "Pod DNS name default namespace". For "How do ConfigMaps and Secrets differ, and what size limit applies?" the rewritten query pulled `kustomization.md` instead of the pages with the size limit (top rerank score 0.02), so the agent answered half the question and declined the rest. The retry step that should catch this is off by default.
- **Faithfulness slips.** On a few lookups the agent added claims that the retrieved text does not fully support. An optional verification step exists (`VERIFY_GROUNDING=true`) but is off because it adds an LLM call.
- **Low-confidence refusal is off by default.** It caused false refusals in testing, so `RELEVANCE_THRESHOLD` stays empty until calibrated.
- **Guardrails are heuristic.** Redaction will miss unusual formats, and a determined attacker can rephrase around the injection patterns.
- **The manifest validator is an offline structural check**, not `kubectl apply --dry-run=server`.
- **Free-tier limits.** The Groq daily token quota is the real capacity limit (about 100 answers a day at roughly 2,000 tokens each); when it runs out visitors see "temporarily unavailable". The log database resets whenever the container is recreated.
- **LLM judge.** Scores come from a model judge with coarse steps (0, 0.5, 1) and a small question set, so differences of one or two questions are noise.

## Run it

### With Docker (3 commands)

```bash
git clone https://github.com/ParsaniyaVasukumar/kubeassist.git && cd kubeassist
docker build -t kubeassist .
docker run -p 7860:7860 -e GROQ_API_KEY=your_key -e GROQ_MODEL=openai/gpt-oss-20b kubeassist
```

Open http://localhost:7860.

The search index (`data/index/`) is stored with Git LFS, so run `git lfs install` before cloning. Without it the clone contains only placeholder files and the app will fail on the first question.

### Locally (Windows PowerShell)

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env                    # add your free Groq or Gemini key

git clone --depth 1 --filter=blob:none --sparse https://github.com/kubernetes/website data/website
cd data/website; git sparse-checkout set content/en/docs; cd ../..
python -m src.cli ingest                  # about 30 minutes of CPU embedding the first time
uvicorn src.api.app:create_app --factory --port 8000
```

No API key? Install Ollama, run `ollama pull qwen2.5:7b`, and set `LLM_PROVIDER=ollama` in `.env`.

### Evaluate and test

```powershell
python -m evals.run_experiments                              # free retrieval ablation table
python -m evals.run_eval --system agent --resume             # LLM run; re-run with --resume after a rate limit
python -m evals.diff_results baseline_v2 agent               # per-question comparison
python -m evals.check_gate gate_check --min hit_rate=0.88 --min mrr=0.75
ruff check . ; pytest -q                                     # 107 tests
```

## Project layout

```
src/ingestion/    loader, markdown-aware chunker
src/retrieval/    dense search, BM25, fusion, reranker, pipeline
src/agent/        LangGraph graph, calculator and manifest validator
src/guardrails/   PII redaction, injection check, output guard
src/api/          FastAPI app, cache, rate limiter, SQLite log, web UI (static/)
evals/            eval set, runner, metrics, gate, results/
tests/            107 pytest and front-end tests
docs/DEPLOY.md    optional Hugging Face Spaces steps (needs a paid plan)
```

## CI

`ci.yml` runs lint and tests on every push. `retrieval-gate.yml` runs the retrieval evaluation on the free CPU runner and fails the build if hit rate drops below 0.88 or MRR below 0.75. The LLM-judged metrics cost API tokens, so they are run by hand.