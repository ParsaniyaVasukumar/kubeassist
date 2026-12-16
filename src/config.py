"""Central configuration. Everything is overridable via .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "data" / "website" / "content" / "en" / "docs"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))
COLLECTION = "kube_docs"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "5"))

# Retrieval pipeline (Week 3)
CANDIDATES = int(os.getenv("CANDIDATES", "30"))      # chunks fetched from EACH retriever before fusion
RERANK_TOP = int(os.getenv("RERANK_TOP", "20"))      # fused candidates passed to the cross-encoder
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
# Provider used as the evaluation judge. A different one than LLM_PROVIDER reduces self-grading bias.
JUDGE_PROVIDER = (os.getenv("JUDGE_PROVIDER") or LLM_PROVIDER).lower()

# Every provider below exposes an OpenAI-compatible API, so switching is a config change.
PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": os.getenv("GEMINI_API_KEY", ""),
        "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",  # ignored by Ollama but required by the client
        "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    },
}

# Agent (Week 4)
_thr = os.getenv("RELEVANCE_THRESHOLD", "").strip()
RELEVANCE_THRESHOLD = float(_thr) if _thr else None   # reranker score below this = weak retrieval; None = disabled
MAX_RETRIEVAL_ROUNDS = int(os.getenv("MAX_RETRIEVAL_ROUNDS", "2"))
VERIFY_GROUNDING = os.getenv("VERIFY_GROUNDING", "false").lower() == "true"   # extra LLM call per answer
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "3"))
AGENT_MODE = os.getenv("AGENT_MODE", "hybrid_rerank")
AGENT_MAX_PER_SOURCE = int(os.getenv("AGENT_MAX_PER_SOURCE", "2"))
# Search with original + rewritten query. Off by default: RELEVANCE_THRESHOLD was calibrated without it (scores differ by mode).
AGENT_MULTI_QUERY = os.getenv("AGENT_MULTI_QUERY", "false").lower() == "true"

# API (Week 5)
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))   # per client IP; protects free-tier quotas
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "3600"))
CACHE_SIZE = int(os.getenv("CACHE_SIZE", "256"))
LOG_DB = Path(os.getenv("LOG_DB", ROOT / "data" / "requests.db"))
WARMUP = os.getenv("WARMUP", "true").lower() == "true"            # load models at startup instead of on first request
# List prices used only for cost *estimates* (defaults: gpt-oss-20b on Groq, USD per 1M tokens). The free tier costs nothing.
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", "0.17"))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", "0.36"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "2"))   # simultaneous answers; more would only thrash a small CPU

# Vector index backend: "chroma" (what ingestion writes), "array" (portable numpy export, used in Docker), or "auto"
INDEX_BACKEND = os.getenv("INDEX_BACKEND", "auto").lower()
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "data" / "index"))
