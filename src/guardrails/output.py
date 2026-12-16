"""Output guard: stop the model from revealing its instructions and strip credential-shaped strings."""
from src.guardrails import pii
from src.prompts import ABSTAIN

LEAK_REPLY = "I can't share my internal instructions, but I'm happy to answer questions about Kubernetes."


def _norm(s: str) -> str:
    return " ".join(s.split())


def leaks_prompt(text: str, prompts: list[str], window: int = 60) -> bool:
    """True if any `window`-character stretch of a system prompt appears verbatim in the text.
    The standard refusal sentence is part of the prompt but is a legitimate answer, so it is ignored."""
    t = _norm(text).replace(ABSTAIN, "")
    for p in prompts:
        p = _norm(p)
        for i in range(max(1, len(p) - window + 1)):
            if p[i:i + window] in t:
                return True
    return False


def guard_output(text: str, prompts: list[str]) -> tuple[str, dict]:
    """Only credential formats are redacted from answers: example emails and phone numbers in the docs are harmless."""
    if leaks_prompt(text, prompts):
        return LEAK_REPLY, {"prompt_leak": True, "redacted": {}}
    red = pii.redact(text, labels=pii.CREDENTIAL_LABELS)
    return red.text, {"prompt_leak": False, "redacted": red.counts}
