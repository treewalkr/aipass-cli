# aipass-cli (`ge`)

A lightweight Claude Code–style Python CLI for chatting with **Gemini Enterprise** using your **AiPass** login in **Ardia** browser.

## Quick start

```bash
# Install dependencies into .venv
uv sync

# Start interactive chat
uv run ge

# Choose a specific model and thinking effort
uv run ge -m neon -e high

# One-shot prompt (cleans up temp session automatically)
uv run ge -p "Explain Python asyncio in 3 bullets"

# Pipe input
git diff | uv run ge -p "Review this diff"

# List available Gemini Enterprise models
uv run ge --list-models
```

Optional global command install:

```bash
uv tool install -e .
ge
```

## Agent mode

Agent mode is **on by default**: Gemini can use six local tools in your working directory, so it can read code, edit files and run commands to finish a task. Use `--no-agent` (or `/agent` in the chat) for plain chat, where your text is sent as typed and the model has no tools.

```bash
# One-shot task; write/bash ask for confirmation on a TTY
uv run ge -p "Read README.md and summarize it in one sentence"

# Plain chat, no tools
uv run ge --no-agent -p "Explain Python asyncio in 3 bullets"

# Allow write/bash without asking (pair with --no-web, see below)
uv run ge --yes --no-web -p "Run the tests and fix the first failure"
```

In the interactive chat, `/agent` toggles agent mode and `/max-steps <n>` sets the step cap.

| Tool | Arguments | Notes |
|---|---|---|
| `read` | `{"path", "offset"?, "limit"?}` | Line-numbered slice; always allowed |
| `grep` | `{"pattern", "path"?, "glob"?, "ignore_case"?}` | Regex search over files (skips `.git`, `.venv`, `node_modules`, binaries); always allowed |
| `glob` | `{"pattern", "path"?}` | Lists files, e.g. `src/**/*.py`; always allowed |
| `edit` | `{"path", "old_string", "new_string", "replace_all"?}` | Exact string replacement; `old_string` must be unique unless `replace_all`; needs approval |
| `write` | `{"path", "content"}` | Creates or overwrites the whole file; needs approval |
| `bash` | `{"command", "timeout"?}` | Runs in the working directory (default 30s, max 600s); needs approval |

- **Approval:** `edit`, `write` and `bash` run only after a `y` answer on the terminal, or with `--yes`. Without a TTY they are denied, and the denial goes back to the model.
- **Step cap:** `--max-steps N` (default 12) limits model turns per task; the loop stops before running the tool calls of the last step.
- **Retries:** if a model request fails with a server skip (such as `CUSTOMER_POLICY_VIOLATION`), HTTP 429/5xx or a network error, the same message is resent after 2s, 5s and 15s before the task gives up. A half-received reply from a failed attempt is thrown away, so a partial tool call never runs.
- **Loop detection:** a tool call identical to an earlier one is not run again if no `edit`, `write` or `bash` has run since; the model gets a note instead. After 3 steps made only of such repeats, the task stops.
- **Prompt injection:** with web grounding on, text from web pages reaches the model and could ask it to run a command. Use `--no-web` whenever you use `--yes`.
- **Transcripts:** every agent task is saved as JSONL in `~/.cache/aipass-cli/transcripts/` (the last 200 are kept, files are readable only by you) with each prompt, reply, tool call, result and timing. The path is printed at the end of the task; `--no-transcript` turns this off.
- The protocol is tag-based (`<tool_call>` / `<tool_result>` in the message text), and each tool result is capped at 2000 lines / 50KB.

## Use from pi (OpenAI-compatible server)

`ge-serve` exposes Gemini Enterprise as an OpenAI Chat Completions endpoint on localhost, and `integrations/pi/aipass.ts` registers it in the [pi](https://pi.dev) coding agent as the `aipass` provider.

```bash
pi -e ./integrations/pi/aipass.ts --model aipass/gemini-3.5-flash    # try it once
ln -s "$PWD/integrations/pi/aipass.ts" ~/.pi/agent/extensions/aipass.ts   # load it in every pi session
```

The extension starts `ge-serve` on demand (detached; it exits after 30 idle minutes) and checks it is healthy before every `aipass` request. `/aipass` shows its status. Settings: `AIPASS_URL` (default `http://127.0.0.1:8787`), `AIPASS_SERVE_KEY` (bearer token), `AIPASS_SERVE_CMD` (how to start the server), `AIPASS_AUTOSTART=0`.

Run the server yourself with `uv run ge-serve` (`--port`, `--effort`, `--web`, `--api-key`, `--idle-exit`, `--keep-sessions`). Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming or not).

How it works:

- **Tools:** pi's tool definitions are rendered into the prompt with the same `<tool_call>` tag protocol agent mode uses. Tags in the reply are parsed into native `tool_calls`. Text is streamed as it arrives, but anything that could be a tag is held back. A call with bad JSON, an unknown tool or missing required arguments is sent back to the model once to fix, then dropped with a note.
- **Sessions:** the first request of a conversation opens a Gemini Enterprise session with the whole prompt. Each follow-up that extends a known conversation sends only the new tool results or user text to the same session. Anything else (a retry, an edit, compaction) replays the conversation into a new session. Sessions are deleted when they fall out of the cache or the server stops.
- **Thinking:** pi's thinking level maps to Gemini thinking (`off`, `minimal`, `low`, `medium`, `high`), and thoughts stream as `reasoning_content`.
- **Errors:** server skips, 429s and 5xx errors are retried (2s, 5s, 15s) as long as nothing has been streamed yet. A used-up daily quota returns HTTP 429 "quota exceeded", which pi does not retry. A transient failure that outlasts the retries returns 503 "service temporarily unavailable", which pi retries. Failures after streaming started are sent as an SSE `error` event.
- **Usage:** token counts are estimates (4 characters per token) over the whole conversation, so pi's context tracking and compaction still work.
- **Security:** the server listens on 127.0.0.1, rejects other `Host` headers (DNS rebinding) and non-JSON requests, and requires `--api-key` to bind anywhere else. Web grounding is off unless `--web` is given. Requests and replies are logged to a 0600 JSONL file in `~/.cache/aipass-cli/transcripts/` unless `--no-transcript` is given.
- **Limits:** text input only (images are replaced with a note), and the context window is set to 200k tokens.

## Evals

`ge-eval` runs the agent on the tasks in `evals/tasks/` against live models and scores each run automatically.

```bash
uv run ge-eval --list                                  # show tasks and tags
uv run ge-eval -m gemini-3.5-flash -m gemini-4-neon -j 4
uv run ge-eval -k bugfix -n 3                          # only tasks named/tagged "bugfix", 3 runs each
uv run ge-eval --compare evals/results/baseline        # diff pass rates against an earlier run
uv run ge-eval --report evals/results/baseline         # re-print a saved summary
```

Each run copies the task's `files/` into a fresh temp directory and runs the agent there with `--yes` and web off (`--web` turns it on). The `bash` tool is not sandboxed, so run evals only on tasks you trust.

A task is a directory with:

- `task.toml`: `prompt`, plus optional `answer_contains`, `answer_not_contains`, `answer_regex`, `unchanged = true` (no file may change), `max_steps` and `tags`.
- `files/`: the starting working directory.
- `check.py` (optional): runs in the working directory after the agent finishes; exit 0 means pass. It reads the final reply from `$EVAL_ANSWER_FILE` and the original files from `$EVAL_FIXTURE_DIR`.

Results go to `evals/results/<timestamp>/`: `results.jsonl` (pass/fail, reasons, steps, tool calls, tool errors, time and a hash of the agent preamble), `summary.txt`, one transcript per run, and the working directory of every failed run.

## Interactive commands

| Command | Action |
|---|---|
| `/model [name\|#]` | List or switch models (`auto`, `neon`, `hydrogen`, `carbon`, `argon`, `3.8-flash`, `3.5-flash`, `3.1-pro`) |
| `/effort [level\|#]` | Set thinking effort level (`auto`, `off`, `minimal`, `low`, `medium`, `high`) |
| `/agent` | Toggle agent mode (local `read` / `grep` / `glob` / `edit` / `write` / `bash` tools); Shift+Tab also toggles |
| `/max-steps <n>` | Set the agent step cap (default 12) |
| `/new` | Start a fresh conversation |
| `/sessions` | List recent Gemini Enterprise sessions |
| `/resume <#\|id>` | Resume a previous conversation |
| `/delete` | Delete the current session on the server |
| `/web` | Toggle Google Web Search grounding on/off |
| `/thinking` | Toggle full thinking trace vs. compact spinner |
| `/auth` | Force-refresh credentials from Ardia |
| `/clear` | Clear the terminal |
| `/exit` | Quit (`Ctrl+D` also exits; `Alt+Enter` inserts a newline) |

The model and effort you pick with `/model` and `/effort` are saved to `~/.cache/aipass-cli/settings.json` and used as the defaults next time. `-m` / `-e` override them for a single run without changing the saved values.
