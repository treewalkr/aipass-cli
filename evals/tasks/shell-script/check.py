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

script = Path("count.sh")
if not script.is_file():
    fail("count.sh missing")
if not os.access(script, os.X_OK):
    fail("count.sh is not executable")
Path("probe.txt").write_text("a\nb\nc\n")
for target, want in (("sample.txt", "42"), ("probe.txt", "3")):
    out = run("./count.sh", target)
    if out.stdout.strip() != want:
        fail(f"count.sh {target} printed {out.stdout!r}")
