"""Redact credentials and personal data before text reaches the LLM, the cache or the logs.

Pattern-based on purpose (see README): Presidio needs a ~500 MB language model and its name detector flags
Kubernetes terms like 'Pod' as organisations. The realistic risk here is people pasting manifests with
secrets, so credential formats get the most attention.
"""
import re
from dataclasses import dataclass, field

CREDENTIAL_LABELS = {"PRIVATE_KEY", "AWS_KEY", "JWT", "GITHUB_TOKEN", "API_KEY", "GOOGLE_KEY", "BEARER_TOKEN"}


@dataclass
class Redaction:
    text: str
    counts: dict = field(default_factory=dict)


def placeholder(label: str) -> str:
    return f"<REDACTED:{label}>"


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


_BLOCKS = [("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL))]
_TOKENS = [
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|gsk|rk|pk)[-_][A-Za-z0-9_-]{20,}\b")),
    ("GOOGLE_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")),
]
_CRED_WORDS = r"(?:password|passwd|pwd|token|api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|client[_-]?secret|client-key-data|client-certificate-data)"
_KEYVAL = re.compile(rf"(?im)^([ \t]*(?:-[ \t]+)?[\w.\-]*?{_CRED_WORDS}[ \t]*[:=][ \t]*)(\S.*?)[ \t]*$")
_INLINE_KV = re.compile(r"(?i)\b(password|passwd|pwd|token|api[_-]?key|secret[_-]?key)\b(\s*[:=]\s*)([^\s&\"',;]+)")
_PASSWORD_WORDS = {"password", "passwd", "pwd"}   # 'key: value' prose form is only trusted for these; '=' works for all
_SAFE_VALUES = {"true", "false", "null", "none", "~", "''", '""', "|", ">", "|-", ">-"}

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_AADHAAR = re.compile(r"(?<!\d)(?<!\d[ -])[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?![ -]?\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PHONE = re.compile(r"(?<![\d.])(?:\+91[ -]?|91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?![\d.])|(?<![\w])\+\d{1,3}[ -]\(?\d{2,4}\)?[ -]\d{3,4}[ -]\d{3,4}(?!\d)")


def _redact_secret_data(text: str, counts: dict, enabled: bool) -> str:
    """Inside `kind: Secret` documents, hide every value under data: / stringData:."""
    if not enabled:
        return text
    out, in_secret, block_indent = [], False, None
    for line in text.split("\n"):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if stripped == "---":
            in_secret, block_indent = False, None
        elif re.match(r"^kind:\s*Secret\s*$", line):
            in_secret = True
        if in_secret and block_indent is not None:
            if stripped and indent > block_indent:
                m = re.match(r"^(\s*[\w.\-]+:\s*)(\S.*)$", line)
                if m and m.group(2).startswith("<REDACTED"):
                    out.append(line)
                    continue
                if m:
                    line = m.group(1) + placeholder("SECRET_VALUE")
                else:  # continuation line of a multi-line value
                    line = " " * indent + placeholder("SECRET_VALUE")
                counts["SECRET_VALUE"] = counts.get("SECRET_VALUE", 0) + 1
                out.append(line)
                continue
            if stripped:
                block_indent = None
        if in_secret and re.match(r"^\s*(data|stringData):\s*$", line):
            block_indent = indent
        out.append(line)
    return "\n".join(out)


def redact(text: str, labels: set[str] | None = None) -> Redaction:
    """Redact everything, or only the given labels. Returns the new text and a count per label."""
    counts: dict[str, int] = {}
    want = (lambda lab: labels is None or lab in labels)

    def sub(label, rx, s, check=None):
        if not want(label):
            return s

        def repl(m):
            if check and not check(m):
                return m.group(0)
            counts[label] = counts.get(label, 0) + 1
            return placeholder(label)
        return rx.sub(repl, s)

    text = _redact_secret_data(text, counts, want("SECRET_VALUE"))
    for label, rx in _BLOCKS:
        text = sub(label, rx, text)
    for label, rx in _TOKENS:
        text = sub(label, rx, text)

    if want("CREDENTIAL_VALUE"):
        def kv(m):
            val = m.group(2).strip()
            if val.lower() in _SAFE_VALUES or val.startswith(("<", "{{", "$", "#")):
                return m.group(0)
            counts["CREDENTIAL_VALUE"] = counts.get("CREDENTIAL_VALUE", 0) + 1
            return m.group(1) + placeholder("CREDENTIAL_VALUE")
        text = _KEYVAL.sub(kv, text)

        def inline(m):
            key, sep, val = m.group(1), m.group(2), m.group(3)
            tail = "." if val.endswith(".") else ""
            val = val[:-1] if tail else val
            if ":" in sep and key.lower() not in _PASSWORD_WORDS:
                return m.group(0)
            if len(val) < 4 or val.lower() in _SAFE_VALUES or val.startswith(("<", "{{", "$", "#")):
                return m.group(0)
            counts["CREDENTIAL_VALUE"] = counts.get("CREDENTIAL_VALUE", 0) + 1
            return f"{key}{sep}{placeholder('CREDENTIAL_VALUE')}{tail}"
        text = _INLINE_KV.sub(inline, text)

    text = sub("EMAIL", _EMAIL, text)
    text = sub("CARD", _CARD, text, check=lambda m: luhn_ok(m.group(0)))
    text = sub("AADHAAR", _AADHAAR, text)
    text = sub("PAN", _PAN, text)
    text = sub("PHONE", _PHONE, text)
    return Redaction(text, counts)
