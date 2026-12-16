"""Deterministic tools used by the agent: a safe calculator and an offline Kubernetes manifest validator."""
import ast
import operator
import re

import yaml

# ---------------- calculator ----------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def calculate(expression: str) -> float:
    """Evaluate plain arithmetic only (no names, calls or attributes)."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        raise ValueError("unsupported expression")
    return ev(ast.parse(expression.strip(), mode="eval"))


def fmt_number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.6g}"


# ---------------- manifest validator ----------------
FENCE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)```", re.DOTALL)
KNOWN_API = {
    "Pod": "v1", "Service": "v1", "ConfigMap": "v1", "Secret": "v1", "Namespace": "v1",
    "PersistentVolumeClaim": "v1", "PersistentVolume": "v1", "ServiceAccount": "v1",
    "Deployment": "apps/v1", "StatefulSet": "apps/v1", "DaemonSet": "apps/v1", "ReplicaSet": "apps/v1",
    "Job": "batch/v1", "CronJob": "batch/v1",
    "Ingress": "networking.k8s.io/v1", "NetworkPolicy": "networking.k8s.io/v1",
}
WORKLOADS = {"Deployment", "StatefulSet", "DaemonSet", "ReplicaSet"}


def extract_manifest(text: str) -> str | None:
    """Return a YAML manifest embedded in a chat message, or None."""
    m = FENCE.search(text)
    candidate = m.group(1) if m else None
    if candidate is None:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if re.match(r"\s*(apiVersion|kind)\s*:", line):
                candidate = "\n".join(lines[i:])
                break
    if candidate and re.search(r"^\s*apiVersion\s*:", candidate, re.MULTILINE) and re.search(r"^\s*kind\s*:", candidate, re.MULTILINE):
        return candidate.strip("\n")
    return None


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _check_containers(containers, where: str, issues: list[str]):
    if not isinstance(containers, list) or not containers:
        issues.append(f"error: {where}.containers must be a non-empty list")
        return
    for i, c in enumerate(containers):
        if not isinstance(c, dict):
            issues.append(f"error: {where}.containers[{i}] must be a mapping")
            continue
        label = c.get("name", f"#{i}")
        if not c.get("name"):
            issues.append(f"error: {where}.containers[{i}] is missing 'name'")
        if not c.get("image"):
            issues.append(f"error: container '{label}' is missing 'image'")
        for port in c.get("ports") or []:
            if isinstance(port, dict) and not isinstance(port.get("containerPort"), int):
                issues.append(f"error: container '{label}' has a non-integer containerPort")


def _check_doc(doc, idx: int, issues: list[str]) -> str | None:
    tag = f"doc {idx}"
    if not isinstance(doc, dict):
        issues.append(f"error: {tag} is not a YAML mapping")
        return None
    kind, api = doc.get("kind"), doc.get("apiVersion")
    if not api:
        issues.append(f"error: {tag} is missing 'apiVersion'")
    if not kind:
        issues.append(f"error: {tag} is missing 'kind'")
        return None
    tag = f"{kind} (doc {idx})"
    if not (_get(doc, "metadata", "name") or _get(doc, "metadata", "generateName")):
        issues.append(f"error: {tag} is missing metadata.name")
    if kind in KNOWN_API and api and api != KNOWN_API[kind]:
        issues.append(f"error: {tag} should use apiVersion '{KNOWN_API[kind]}', found '{api}'")

    spec = doc.get("spec") if isinstance(doc.get("spec"), dict) else {}
    if kind in WORKLOADS:
        selector = _get(spec, "selector", "matchLabels")
        labels = _get(spec, "template", "metadata", "labels") or {}
        if not selector:
            issues.append(f"error: {tag} needs spec.selector.matchLabels")
        elif any(labels.get(k) != v for k, v in selector.items()):
            issues.append(f"error: {tag} spec.selector.matchLabels does not match spec.template.metadata.labels")
        _check_containers(_get(spec, "template", "spec", "containers"), "spec.template.spec", issues)
    elif kind == "Pod":
        _check_containers(spec.get("containers"), "spec", issues)
    elif kind == "Service":
        if not spec.get("ports") and spec.get("type") != "ExternalName":
            issues.append(f"error: {tag} needs spec.ports")
        if not spec.get("selector") and spec.get("type") != "ExternalName":
            issues.append(f"warning: {tag} has no spec.selector, so it will not route to any Pods automatically")
    elif kind == "CronJob":
        if not spec.get("schedule"):
            issues.append(f"error: {tag} needs spec.schedule")
        if not spec.get("jobTemplate"):
            issues.append(f"error: {tag} needs spec.jobTemplate")
    elif kind == "Job":
        restart = _get(spec, "template", "spec", "restartPolicy")
        if restart not in ("Never", "OnFailure"):
            issues.append(f"error: {tag} spec.template.spec.restartPolicy must be Never or OnFailure")
        _check_containers(_get(spec, "template", "spec", "containers"), "spec.template.spec", issues)
    return kind


def validate_manifest(text: str) -> dict:
    """Offline sanity checks. Not a replacement for `kubectl apply --dry-run=server`."""
    issues: list[str] = []
    kinds: list[str] = []
    try:
        docs = [d for d in yaml.safe_load_all(text) if d is not None]
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        return {"ok": False, "kinds": [], "issues": [f"error: invalid YAML{where}: {getattr(e, 'problem', e)}"]}
    if not docs:
        return {"ok": False, "kinds": [], "issues": ["error: no YAML documents found"]}
    for i, doc in enumerate(docs, 1):
        kind = _check_doc(doc, i, issues)
        if kind:
            kinds.append(kind)
    return {"ok": not any(x.startswith("error") for x in issues), "kinds": kinds, "issues": issues}


def format_validation(res: dict) -> str:
    head = f"Manifest check ({', '.join(res['kinds']) or 'unknown kind'}): " + \
           ("no structural errors found" if res["ok"] else "problems found")
    body = "\n".join(f"- {i}" for i in res["issues"])
    note = "\n(Offline structural check only; confirm with `kubectl apply --dry-run=server -f file.yaml`.)"
    return head + ("\n" + body if body else "") + note
