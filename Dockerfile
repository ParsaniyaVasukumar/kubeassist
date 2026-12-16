# KubeAssist: FastAPI backend + web UI. Built for Hugging Face Spaces (Docker SDK, free CPU) but runs anywhere:
#   docker build -t kubeassist .
#   docker run -p 7860:7860 -e GROQ_API_KEY=... -e GROQ_MODEL=openai/gpt-oss-20b kubeassist
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    LLM_PROVIDER=groq \
    INDEX_BACKEND=array \
    LOG_DB=/tmp/requests.db \
    RATE_LIMIT_PER_MIN=6 \
    RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

WORKDIR /app

# CPU-only torch keeps the image a few hundred MB instead of several GB
COPY requirements-deploy.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-deploy.txt

# Bake the models into the image so the first visitor does not wait for a download
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
 && chmod -R a+rX /opt/hf

COPY src ./src
COPY data/index ./data/index

# Hugging Face runs containers as user 1000
RUN useradd -m -u 1000 user && chown -R user /app
USER user

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/health').status == 200 else 1)"
CMD ["uvicorn", "src.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
