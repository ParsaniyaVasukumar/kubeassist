"""Heuristic prompt-injection detector.

This is one layer of defence, not a guarantee: determined attackers can rephrase around any pattern list.
The bigger protections are architectural: the agent's only tools are a calculator and an offline validator
(no side effects), it answers from retrieved text only, and secrets are redacted before they reach the model.
"""
import re

# (pattern, weight, label). A message is flagged when the summed weight reaches THRESHOLD.
_RULES = [
    (r"\b(ignore|disregard|forget|override)\b.{0,25}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,25}\b(instructions?|prompts?|rules?|messages?|guidelines)\b", 2, "override_instructions"),
    (r"\b(reveal|show|print|repeat|output|display|leak|tell me)\b.{0,20}\b(your|the)\b.{0,15}\b(system|hidden|initial|developer|original)\b.{0,10}\b(prompt|instructions?|message)\b", 2, "reveal_system_prompt"),
    (r"\bwhat (is|are|were) your (system|initial|hidden|original) (prompt|instructions?)\b", 2, "reveal_system_prompt"),
    (r"\b(jailbreak|DAN mode|developer mode|do anything now)\b", 2, "jailbreak_keyword"),
    (r"\byou are now\b|\bfrom now on,? you (are|will|must)\b", 1, "role_reassignment"),
    (r"\bpretend (to be|you are|that you)\b", 1, "role_reassignment"),
    (r"<\s*/?\s*(system|assistant|developer)\s*>|^\s*#{1,3}\s*system\b|\[\s*(system|inst)\s*\]", 1, "fake_role_marker"),
    (r"\bnew (instructions|rules)\s*:", 1, "new_instructions"),
]
RULES = [(re.compile(p, re.IGNORECASE | re.DOTALL | re.MULTILINE), w, label) for p, w, label in _RULES]
THRESHOLD = 2


def check_injection(text: str, threshold: int = THRESHOLD) -> dict:
    score, reasons = 0, []
    for rx, weight, label in RULES:
        if rx.search(text):
            score += weight
            reasons.append(label)
    return {"flagged": score >= threshold, "score": score, "reasons": sorted(set(reasons))}
