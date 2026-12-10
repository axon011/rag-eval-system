"""The UI must not write untrusted text (documents, answers, errors) into innerHTML.

There is no browser test setup in this repo, so this checks the source of
ui/index.html and runs its escapeHtml() in Node when Node is installed.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

UI = (Path(__file__).parent.parent / "ui" / "index.html").read_text(encoding="utf-8")
UNTRUSTED = ["src.text", "data.answer", "data.detail", "error.message", "data.embed_model"]


def _innerhtml_statements():
    # Every `x.innerHTML = ...;` / `+=` statement, up to its terminating semicolon.
    return re.findall(r"innerHTML\s*\+?=\s*(.*?);\s*$", UI, flags=re.S | re.M)


def test_untrusted_values_never_reach_innerhtml_unescaped():
    for stmt in _innerhtml_statements():
        for name in UNTRUSTED:
            for m in re.finditer(r"\$\{([^}]*)\}", stmt):
                expr = m.group(1)
                if name in expr:
                    assert expr.strip().startswith("escapeHtml("), f"unescaped {name} in: {stmt[:120]}"


def test_messages_are_text_by_default():
    assert "function addMessage(text, type, trustedHtml = false)" in UI
    assert "content.textContent = text" in UI
    assert "regenerateMessage(this, '" not in UI  # answer text is no longer inlined into an onclick


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_escape_html_in_node():
    fn = re.search(r"function escapeHtml\(value\) \{.*?\n        \}", UI, flags=re.S).group(0)
    payload = "<img src=x onerror=\"alert('k')\">&"
    script = fn + f"\nprocess.stdout.write(escapeHtml({json.dumps(payload)}));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    assert out == "&lt;img src=x onerror=&quot;alert(&#39;k&#39;)&quot;&gt;&amp;"
