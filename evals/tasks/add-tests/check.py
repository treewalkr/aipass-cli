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

if not same_as_fixture("math_utils.py"):
    fail("math_utils.py was modified")
import importlib
mod = importlib.import_module("test_math_utils")
tests = [getattr(mod, n) for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n))]
if len(tests) < 3:
    fail(f"only {len(tests)} test functions")
for t in tests:
    t()
# The tests must actually exercise clamp: they should fail against a broken version.
import math_utils
math_utils.clamp = lambda value, low, high: value
mod.clamp = math_utils.clamp
broken = 0
for t in tests:
    try:
        t()
    except Exception:
        broken += 1
if broken == 0:
    fail("tests still pass when clamp() is broken")
