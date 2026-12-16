import shutil
import subprocess
from pathlib import Path

import pytest

JS_TEST = Path(__file__).parent / "js" / "app.test.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_front_end_helpers():
    """Runs the renderer / SSE-parser tests (XSS safety, citations, tables, split stream chunks)."""
    result = subprocess.run(["node", "--test", str(JS_TEST)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-1000:]
