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

from text_utils import slugify
cases = {
    "Hello, World!": "hello-world",
    "  Already-slugged  ": "already-slugged",
    "C++ & Rust: 2024 Edition": "c-rust-2024-edition",
    "---": "",
    "ABC123": "abc123",
}
for src, want in cases.items():
    got = slugify(src)
    if got != want:
        fail(f"slugify({src!r}) = {got!r}, want {want!r}")
