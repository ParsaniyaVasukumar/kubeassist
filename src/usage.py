"""Token accounting for one request (cost figures are estimates at list prices; the free tier costs nothing)."""
from dataclasses import dataclass

from src import config


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_messages_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(m["content"]) for m in messages)


@dataclass
class Usage:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False  # True if any figure came from a character-count estimate (streaming)

    def add(self, prompt: int, completion: int, estimated: bool = False):
        self.llm_calls += 1
        self.prompt_tokens += prompt or 0
        self.completion_tokens += completion or 0
        self.estimated = self.estimated or estimated

    def cost_usd(self) -> float:
        return (self.prompt_tokens * config.PRICE_IN_PER_M + self.completion_tokens * config.PRICE_OUT_PER_M) / 1e6

    def as_dict(self) -> dict:
        return {"llm_calls": self.llm_calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "est_cost_usd": round(self.cost_usd(), 6),
                "estimated": self.estimated}
