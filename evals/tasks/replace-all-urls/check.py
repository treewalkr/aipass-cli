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

text = Path("settings.py").read_text()
if "http://" in text:
    fail("http:// still present")
expected = (FIXTURE / "settings.py").read_text().replace("http://", "https://")
if text != expected:
    fail("settings.py changed beyond the URLs")
