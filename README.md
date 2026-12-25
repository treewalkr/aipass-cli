# aipass-cli (`ge`)

Chat with **Gemini Enterprise** from the terminal using your **AiPass** login, or use it as a model provider in the [pi](https://pi.dev) coding agent.

## Install

```bash
uv sync
uv tool install -e .   # optional: makes `ge` available everywhere
```

## Login

Open AiPass (https://de.aipass.net/chat) in the **Ardia** browser, click "ใช้งาน Gemini Enterprise", then run:

```bash
uv run ge login
```

This saves your Gemini Enterprise login cookies in `~/.cache/aipass-cli/auth.json` (readable only by you), so you can close Ardia. The login lasts about a day; `ge login` prints when it runs out. `ge` and pi warn you from two hours before. Nothing can extend it: to get a new one, enter Gemini Enterprise from AiPass in Ardia again. While Ardia is open, `ge` then picks the new login up by itself when the old one runs out; otherwise run `ge login`.

`uv run ge logout` deletes the saved login.

## Chat

```bash
uv run ge                                    # interactive chat
uv run ge -m neon -e high                    # pick a model and thinking effort
uv run ge -p "Explain asyncio in 3 bullets"  # one-shot
git diff | uv run ge -p "Review this diff"   # pipe input
uv run ge --list-models
```

Your last `/model` and `/effort` choices are remembered.

## Quota

Each model has its own daily limit. When a model runs out, `ge` (and pi) switch to the next model in the fallback list, `neon` then `3.5-flash` by default.

```bash
uv run ge --usage                          # today's requests per model
uv run ge --fallback "3.8-flash,auto"      # use a different fallback list
uv run ge --fallback ""                    # no fallback
```

In chat, `/usage` shows the same table and `/fallback neon,3.5-flash` saves a new list. In pi, `/aipass` shows today's usage.

## Agent mode

Agent mode is on by default: Gemini can read, search and edit files and run commands in the current directory. Edits and commands ask for your approval first.

```bash
uv run ge -p "Find where the config is loaded and summarize it"
uv run ge --yes --no-web -p "Run the tests and fix the first failure"   # no approval prompts
uv run ge --read-only -p "Review src/ for bugs"                          # read and search only
uv run ge --no-agent                                                     # plain chat, no tools
```

> Use `--no-web` whenever you use `--yes`, so text from web pages can't trigger commands.

- The project's `AGENTS.md` (or `CLAUDE.md`) is followed: one file per directory, from the repository root down to the current one. Files in your home folder for other agents (`~/.pi`, `~/.claude`) are not read. `--no-context-files` turns this off. It applies only to `ge`: pi and T3 Code load these files themselves.
- Approval prompts show the command, or a preview of the change. There, `a` allows that command (or every edit/write) for the rest of the session.
- Read-only commands such as `ls`, `cat`, `git status` and `git diff` run without asking. Add your own with `/allow uv run pytest`; `/allow` lists them. Searches that include hidden files (`grep -r`, `rg --hidden`) ask, since they could print secrets. So do `rg`, `git diff`, `git show` and `git log -p` when a secret file is among the files they would print.
- Secret files (`.env`, `~/.ssh`, keys, credentials) are off limits, and files outside the current directory or inside `.git` can't be changed.
- Destructive commands (`rm -rf`, force push, `git reset --hard`, `sudo`…) always ask, and are refused under `--yes`.

## Use in pi

```bash
scripts/install-pi.sh                 # one-time setup
pi --model aipass/gemini-3.5-flash
```

The background server starts by itself. Manage it with:

```bash
scripts/serve.sh status | start | stop | restart | logs
```

Run `scripts/serve.sh restart` after pulling new code. Conversations survive a restart or idle exit: the server remembers which Gemini chat holds each one (in `~/.cache/aipass-cli/sessions.json`) and deletes chats unused for 24 hours. A reply with nothing new for 3 minutes is treated as stuck and retried (`ge-serve --stall-timeout`). `scripts/install-pi.sh --uninstall` removes the pi extension.

## Saved logs

Agent tasks and pi requests are logged to `~/.cache/aipass-cli/transcripts/`, readable only by you. Logs hold full prompts, including code. They are deleted after 14 days, and text that looks like a key, token or password is masked first. `--no-transcript` turns logging off.

## Interactive commands

| Command | Action |
|---|---|
| `/model [name\|#]` | List or switch models |
| `/effort [level\|#]` | Set thinking effort: `auto`, `off`, `minimal`, `low`, `medium`, `high` |
| `/agent` | Toggle agent mode (also Shift+Tab) |
| `/max-steps <n>` | Set the agent step limit (default 12) |
| `/read-only` | Toggle read-only agent mode |
| `/allow [prefix]` | List commands that run without asking, or add one |
| `/disallow <prefix>` | Remove a saved command |
| `/usage` | Show today's requests per model |
| `/fallback [models\|off]` | Show or set the models to use when quota runs out |
| `/web` | Toggle web search |
| `/thinking` | Show or hide the thinking trace |
| `/new` | Start a fresh conversation |
| `/sessions` | List recent conversations |
| `/resume <#\|id>` | Resume a conversation |
| `/delete` | Delete the current conversation |
| `/auth` | Refresh the access key and show when the login expires |
| `/login` | Sign in again from Ardia (about once a day) |
| `/logout` | Forget the saved login |
| `/clear` | Clear the screen |
| `/exit` | Quit (also Ctrl+D; Alt+Enter inserts a newline) |

## Evals

```bash
uv run ge-eval --list
uv run ge-eval -m gemini-3.5-flash -j 4
uv run ge-eval --compare evals/results/<earlier-run>
```

Tasks live in `evals/tasks/`; results are saved to `evals/results/`.
