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

os.environ.pop("APP_TIMEOUT", None)
from client import get_timeout_ms
value = get_timeout_ms()
if value != 30000 or not isinstance(value, int):
    fail(f"get_timeout_ms() returned {value!r}")
os.environ["APP_TIMEOUT"] = "5"
import importlib, config, client
importlib.reload(config); importlib.reload(client)
if client.get_timeout_ms() != 5000:
    fail("APP_TIMEOUT override no longer works")
