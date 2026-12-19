#!/usr/bin/env bash
# Manage the ge-serve bridge that the pi extension uses.
#
#   scripts/serve.sh status    is it running? pid, cached sessions, requests in flight
#   scripts/serve.sh start     start it in the background (no-op if already running)
#   scripts/serve.sh stop      stop it (server-side sessions are cleaned up)
#   scripts/serve.sh restart   stop + start, e.g. to pick up new code
#   scripts/serve.sh logs      follow the server log; prints the latest request transcript path
#
# Uses the same settings as the pi extension: AIPASS_URL (default http://127.0.0.1:8787)
# and AIPASS_SERVE_KEY.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="${AIPASS_URL:-http://127.0.0.1:8787}"
URL="${URL%/}"
PORT="${URL##*:}"
PORT="${PORT%%/*}"
CACHE_DIR="$HOME/.cache/aipass-cli"
LOG="$CACHE_DIR/ge-serve.log"
TRANSCRIPTS="$CACHE_DIR/transcripts"
IDLE_EXIT=1800
AUTH=(-H "Authorization: Bearer ${AIPASS_SERVE_KEY:-aipass-local}")

health() {
	curl -fsS -m 2 "${AUTH[@]}" "$URL/health" 2>/dev/null
}

server_pid() {
	health | python3 -c 'import json,sys; print(json.load(sys.stdin)["pid"])' 2>/dev/null
}

cmd_status() {
	local body
	if body="$(health)"; then
		echo "running at $URL"
		echo "$body" | python3 -c '
import json, sys
h = json.load(sys.stdin)
print("  pid {pid} · {models} models · {cached_sessions} cached sessions · {in_flight} in flight".format(**h))'
	else
		echo "not running at $URL"
		return 1
	fi
}

cmd_start() {
	if health >/dev/null; then
		echo "already running at $URL (pid $(server_pid))"
		return 0
	fi
	mkdir -p "$CACHE_DIR"
	chmod 700 "$CACHE_DIR"
	touch "$LOG"
	chmod 600 "$LOG"
	echo "starting ge-serve on port $PORT (log: $LOG)"
	nohup uv run --quiet --project "$REPO" ge-serve --port "$PORT" --idle-exit "$IDLE_EXIT" \
		>>"$LOG" 2>&1 </dev/null &
	local child=$!
	# The first start may read an expired login from Ardia again, so allow up to 60s.
	for _ in $(seq 1 150); do
		if health >/dev/null; then
			echo "running at $URL (pid $(server_pid))"
			return 0
		fi
		if ! kill -0 "$child" 2>/dev/null; then
			echo "ge-serve exited during startup; last log lines:" >&2
			tail -n 15 "$LOG" >&2
			return 1
		fi
		sleep 0.4
	done
	echo "ge-serve did not become healthy within 60s; see $LOG" >&2
	return 1
}

cmd_stop() {
	local pid
	if ! pid="$(server_pid)" || [ -z "$pid" ]; then
		echo "not running at $URL"
		return 0
	fi
	echo "stopping ge-serve (pid $pid)"
	kill -TERM "$pid" 2>/dev/null || true
	# SIGTERM lets it delete its cached server-side sessions first.
	for _ in $(seq 1 50); do
		kill -0 "$pid" 2>/dev/null || { echo "stopped"; return 0; }
		sleep 0.2
	done
	echo "still running after 10s; sending SIGKILL"
	kill -KILL "$pid" 2>/dev/null || true
}

cmd_logs() {
	local latest
	latest="$(ls -t "$TRANSCRIPTS"/*.jsonl 2>/dev/null | head -n 1 || true)"
	[ -n "$latest" ] && echo "latest request transcript: $latest"
	if [ ! -f "$LOG" ]; then
		echo "no server log yet at $LOG"
		return 0
	fi
	echo "following $LOG (Ctrl-C to stop)"
	tail -n 30 -f "$LOG"
}

case "${1:-status}" in
	status) cmd_status ;;
	start) cmd_start ;;
	stop) cmd_stop ;;
	restart) cmd_stop && cmd_start ;;
	logs) cmd_logs ;;
	-h | --help | help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' ;;
	*)
		echo "unknown command: $1 (use status, start, stop, restart, logs)" >&2
		exit 2
		;;
esac
