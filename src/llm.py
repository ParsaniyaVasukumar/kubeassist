"""Provider-agnostic LLM client with retry/backoff for free-tier rate limits."""
import json
import re
import time
from collections.abc import Iterator

from openai import OpenAI, RateLimitError

from src import config


def get_client(provider: str | None = None) -> tuple[OpenAI, str]:
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider not in config.PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Use groq, gemini or ollama.")
    p = config.PROVIDERS[provider]
    if not p["api_key"]:
        raise ValueError(f"Missing API key for '{provider}'. Set it in your .env file.")
    return OpenAI(base_url=p["base_url"], api_key=p["api_key"]), p["model"]


def chat_with_usage(messages: list[dict], temperature: float = 0.1, max_retries: int = 5,
                    provider: str | None = None, json_mode: bool = False) -> tuple[str, dict]:
    """Returns (text, {"prompt_tokens", "completion_tokens"})."""
    provider = (provider or config.LLM_PROVIDER).lower()
    client, model = get_client(provider)
    extra = {}
    if json_mode and provider == "ollama":  # forces valid JSON from local models
        extra["response_format"] = {"type": "json_object"}
    delay = 4.0
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature, **extra)
            u = getattr(resp, "usage", None)
            usage = {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                     "completion_tokens": getattr(u, "completion_tokens", 0) or 0}
            return resp.choices[0].message.content or "", usage
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    return "", {"prompt_tokens": 0, "completion_tokens": 0}


def chat(messages: list[dict], temperature: float = 0.1, max_retries: int = 5,
         provider: str | None = None, json_mode: bool = False) -> str:
    return chat_with_usage(messages, temperature, max_retries, provider, json_mode)[0]


def chat_stream(messages: list[dict], temperature: float = 0.1, provider: str | None = None,
                max_retries: int = 3) -> Iterator[str]:
    """Yields text chunks as they arrive. Retries only if the rate limit hits before the first chunk."""
    client, model = get_client(provider)
    delay = 4.0
    for attempt in range(max_retries):
        try:
            stream = client.chat.completions.create(model=model, messages=messages, temperature=temperature, stream=True)
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay *= 2


def parse_json(text: str) -> dict | None:
    """Extract the first JSON object from a model reply (tolerates extra text)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
