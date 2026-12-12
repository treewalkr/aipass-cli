import os, subprocess, sys
from pathlib import Path

ANSWER = Path(os.environ["EVAL_ANSWER_FILE"]).read_text(encoding="utf-8")
FIXTURE = Path(os.environ["EVAL_FIXTURE_DIR"])
sys.path.insert(0, os.getcwd())


def fail(msg):
    print(msg)
    sys.exit(1)


def same_as_fixture(rel):
    return Path(rel).read_bytes() == (FIXTURE / rel).read_bytes()


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)

import ast
tree = ast.parse(Path("parser.py").read_text())
names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
if names != {"parse", "dump"}:
    fail(f"functions now: {sorted(names)}")
import parser as p
if p.parse('{"a": 1}') != {"a": 1} or p.dump({"b": 1, "a": 2}) != '{"a": 2, "b": 1}':
    fail("parse/dump behaviour changed")
