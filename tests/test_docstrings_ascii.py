"""Docstrings are ASCII: math is written as reST ``:math:`` or LaTeX, so it
renders in the docs and reads the same in a terminal ``help()``."""

import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "src" / "jitr"


def _docstrings(tree):
    nodes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, nodes):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                yield getattr(node, "name", "<module>"), node, doc


def test_docstrings_are_ascii():
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for name, node, doc in _docstrings(tree):
            for i, line in enumerate(doc.splitlines()):
                bad = sorted({c for c in line if ord(c) > 127})
                if bad:
                    lineno = (node.body[0].lineno if hasattr(node, "body") else 1) + i
                    rel = path.relative_to(SRC.parents[1])
                    offenders.append(f"{rel}:{lineno} {name}: {''.join(bad)}")
    assert not offenders, "non-ASCII in docstrings:\n" + "\n".join(offenders)
