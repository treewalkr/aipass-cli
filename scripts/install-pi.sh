#!/usr/bin/env bash
# Set up aipass-cli for the pi coding agent on this machine:
#   1. install Python dependencies (uv sync)
#   2. link integrations/pi/aipass.ts into ~/.pi/agent/extensions/
#   3. check that pi lists the aipass models
#
#   scripts/install-pi.sh             install
#   scripts/install-pi.sh --uninstall remove the extension link (leaves everything else)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$REPO/integrations/pi/aipass.ts"
EXT_DIR="${PI_EXTENSIONS_DIR:-$HOME/.pi/agent/extensions}"
LINK="$EXT_DIR/aipass.ts"

ok() { printf '  \033[32m✓\033[0m %s\n' "$1"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$1"; }
fail() {
	printf '  \033[31m✗\033[0m %s\n' "$1" >&2
	exit 1
}

if [ "${1:-}" = "--uninstall" ]; then
	if [ -L "$LINK" ] && [ "$(readlink "$LINK")" = "$SOURCE" ]; then
		rm "$LINK"
		ok "removed $LINK"
	elif [ -e "$LINK" ] || [ -L "$LINK" ]; then
		fail "$LINK is not this repo's link; leaving it alone"
	else
		ok "nothing to remove"
	fi
	exit 0
fi

echo "Checking requirements"
command -v uv >/dev/null || fail "uv not found: install it from https://docs.astral.sh/uv/"
ok "uv $(uv --version | awk '{print $2}')"
if command -v pi >/dev/null; then
	ok "pi $(pi --version 2>/dev/null | head -n 1)"
else
	fail "pi not found: install the pi coding agent first"
fi
[ -f "$SOURCE" ] || fail "missing $SOURCE"

echo "Installing Python dependencies"
uv sync --quiet --project "$REPO"
ok "uv sync"

echo "Linking the pi extension"
mkdir -p "$EXT_DIR"
if [ -L "$LINK" ]; then
	target="$(readlink "$LINK")"
	if [ "$target" = "$SOURCE" ]; then
		ok "already linked: $LINK"
	else
		fail "$LINK already links to $target; remove it or run with --uninstall from that repo"
	fi
elif [ -e "$LINK" ]; then
	fail "$LINK exists and is not a link; move it away first"
else
	ln -s "$SOURCE" "$LINK"
	ok "linked $LINK -> $SOURCE"
fi

echo "Checking that pi sees the models"
models="$(pi --list-models 2>/dev/null | awk '$1 == "aipass" {print $2}' || true)"
if [ -n "$models" ]; then
	ok "pi lists $(echo "$models" | wc -l | tr -d ' ') aipass models: $(echo "$models" | tr '\n' ' ')"
else
	fail "pi does not list any aipass models; run 'pi --list-models' to see why"
fi

echo "Checking Gemini Enterprise auth"
if uv run --quiet --project "$REPO" python -c '
from aipass_cli.auth import AuthManager, AUTH_CACHE_FILE
s = AuthManager(cache_path=AUTH_CACHE_FILE).load_cached()
raise SystemExit(0 if s and s.is_valid() else 1)
' 2>/dev/null; then
	ok "cached auth is valid"
else
	warn "no valid cached auth yet; the first request will refresh it through Ardia (run 'uv run ge --refresh-auth' to do it now)"
fi

echo
echo "Done. Use it with:  pi --model aipass/gemini-3.5-flash"
echo "The bridge starts on the first request; manage it with scripts/serve.sh."
