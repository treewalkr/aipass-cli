"""Claude Code-style interactive CLI for Gemini Enterprise."""

from __future__ import annotations

import argparse
import difflib
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.application import get_app_or_none
from prompt_toolkit.formatted_text import HTML, FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from .agent import AgentConfig, AgentError, ToolCall, run_agent_turn
from .auth import (
    AUTH_CACHE_FILE,
    DEFAULT_CACHE_DIR,
    AuthError,
    AuthManager,
    AuthState,
    login_warning,
    parse_iso_epoch,
)
from .client import ApiError, GeminiEnterpriseClient, SessionSummary
from .models import (
    DEFAULT_MODELS,
    EFFORT_LEVELS,
    EffortOption,
    ModelOption,
    resolve_effort,
    resolve_model,
)
from .policy import SAFE_COMMANDS
from .project_context import load_context_files, render_context
from .settings import SETTINGS_FILE, load_settings, save_settings
from .stream_parser import StreamEvent
from .transcript import TRANSCRIPT_DIR, Transcript
from .usage import (
    UsageStore,
    configured_fallback,
    fallback_chain,
    format_age,
    is_quota_exhausted,
    model_key,
)

HISTORY_FILE = DEFAULT_CACHE_DIR / "history"

SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/help", "Show available commands and shortcuts"),
    ("/model", "List or switch model (e.g. /model neon, /model auto)"),
    ("/effort", "Set thinking effort level (auto, off, minimal, low, medium, high)"),
    ("/new", "Start a new conversation"),
    ("/sessions", "List recent Gemini Enterprise sessions"),
    ("/resume", "Resume a session by number or ID (e.g. /resume 1)"),
    ("/delete", "Delete the current session on the server"),
    ("/agent", "Toggle agent mode (read/write/bash tools)"),
    ("/max-steps", "Set the agent step cap (e.g. /max-steps 12)"),
    ("/read-only", "Toggle read-only agent mode (no edit/write/bash)"),
    ("/allow", "List command allow rules, or save one (e.g. /allow uv run pytest)"),
    ("/disallow", "Remove a saved command allow rule"),
    ("/usage", "Show today's requests per model and quota state"),
    ("/fallback", "Show or set models to use when quota runs out (e.g. /fallback neon,3.5-flash)"),
    ("/web", "Toggle Google Web Search grounding on/off"),
    ("/thinking", "Toggle full thinking output on/off"),
    ("/auth", "Refresh the access key and show when the login expires"),
    ("/login", "Sign in again from Ardia (needed about once a day)"),
    ("/logout", "Forget the saved login"),
    ("/clear", "Clear the screen"),
    ("/exit", "Exit the CLI"),
]


class SlashCompleter(Completer):
    """Tab-completes slash commands and `/model <name>` arguments."""

    def __init__(self, get_models: callable) -> None:
        self._get_models = get_models

    def get_completions(self, document, complete_event) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        if " " not in text:
            prefix = text.lower()
            for cmd, desc in SLASH_COMMANDS:
                if cmd.startswith(prefix):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)
            return

        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""
        if cmd == "/model":
            q = arg.lower()
            for m in self._get_models():
                slug = m.slug
                if q in slug.lower() or q in m.display_name.lower():
                    yield Completion(
                        slug,
                        start_position=-len(arg),
                        display=m.display_name,
                        display_meta=m.description,
                    )
        elif cmd == "/effort":
            q = arg.lower()
            for opt in EFFORT_LEVELS:
                if q in opt.slug.lower() or q in opt.display_name.lower():
                    yield Completion(
                        opt.slug,
                        start_position=-len(arg),
                        display=opt.display_name,
                        display_meta=opt.description,
                    )


@dataclass
class ChatState:
    client: GeminiEnterpriseClient
    console: Console
    models: list[ModelOption] = field(default_factory=lambda: list(DEFAULT_MODELS))
    current_model: ModelOption = field(default_factory=lambda: DEFAULT_MODELS[0])
    effort: EffortOption = field(default_factory=lambda: EFFORT_LEVELS[0])
    session_name: str | None = None
    session_title: str = ""
    web_search: bool = True
    show_thinking: bool = False
    recent_sessions: list[SessionSummary] = field(default_factory=list)
    agent_mode: bool = False
    save_transcripts: bool = True
    max_steps: int = 12
    read_only: bool = False
    # Saved bash prefixes that run without asking (settings.json "bash_allow").
    bash_allow: list[str] = field(default_factory=list)
    # "Always" answers given this session: exact bash commands, or "edit"/"write".
    session_allow: set[str] = field(default_factory=set)
    # Model ids tried in order when the current model's daily quota runs out.
    fallback: tuple[str, ...] = ()
    # Load AGENTS.md / CLAUDE.md in agent mode.
    context_files: bool = True
    # (session, text) of the project instructions last sent: they go out once per session.
    instructions_sent: tuple[str, str] | None = None


def _extract_thought_headline(thought_text: str) -> str:
    """Extract the latest bold heading from Gemini's thinking stream, e.g. **Planning**."""
    matches = re.findall(r"\*\*([^\n*]{2,80})\*\*", thought_text)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in thought_text.splitlines() if ln.strip()]
    return lines[-1][:72] if lines else "Thinking…"


def _render_banner(state: ChatState) -> None:
    model_str = state.current_model.display_name
    effort_str = (
        f"[dim]{state.effort.slug}[/dim]"
        if state.effort.slug == "auto"
        else f"[yellow]{state.effort.slug}[/yellow]"
    )
    web_str = "[green]on[/green]" if state.web_search else "[dim]off[/dim]"
    think_str = "[green]full[/green]" if state.show_thinking else "[dim]compact[/dim]"
    agent_str = "[green]on[/green]" if state.agent_mode else "[dim]off[/dim]"
    if state.agent_mode and state.read_only:
        agent_str += " [yellow](read-only)[/yellow]"
    if state.session_name:
        sid = state.session_name.rsplit("/", 1)[-1][-8:]
        sess_str = f"[cyan]…{sid}[/cyan]"
        if state.session_title:
            sess_str += f" ({escape(state.session_title)})"
    else:
        sess_str = "[dim]new chat[/dim]"

    body = (
        f"[bold cyan]Gemini Enterprise[/bold cyan]  [dim]via AiPass[/dim]\n"
        f"[dim]Model:[/dim] [bold]{model_str}[/bold]  "
        f"[dim]· Effort:[/dim] {effort_str}  "
        f"[dim]· Web:[/dim] {web_str}  "
        f"[dim]· Thinking:[/dim] {think_str}  "
        f"[dim]· Agent:[/dim] {agent_str}  "
        f"[dim]· Session:[/dim] {sess_str}\n"
        f"[dim]Type a message, /help for commands, Alt+Enter for newline, Ctrl+D to exit[/dim]"
    )
    state.console.print(Panel(body, border_style="cyan", padding=(0, 1)))


def _login_seconds_left(client: GeminiEnterpriseClient) -> float | None:
    check = getattr(getattr(client, "auth", None), "login_seconds_left", None)
    return check() if check else None


def describe_login(auth_state: AuthState) -> str:
    """One line saying whether Ardia is still needed and when to sign in again."""
    if not auth_state.has_login:
        return (
            "[yellow]Ardia must stay open:[/yellow] its login cookies could not be read. "
            "Update Ardia, then run `ge login` again."
        )
    try:
        expires = parse_iso_epoch(auth_state.login_expires)
    except ValueError:
        return "[green]Login saved.[/green] You can close Ardia; run `ge login` again when it expires."
    hours = max(0, round((expires - time.time()) / 3600))
    when = datetime.fromtimestamp(expires).strftime("%a %H:%M")
    return (
        f"[green]Login saved.[/green] You can close Ardia; "
        f"it lasts until {when} (about {hours}h). After that, enter Gemini Enterprise from AiPass "
        "in Ardia and run `ge login` again."
    )


def _print_help(console: Console) -> None:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Command", style="bold cyan", no_wrap=True)
    table.add_column("Description", style="dim")
    for cmd, desc in SLASH_COMMANDS:
        table.add_row(cmd, desc)
    console.print(table)


def _print_models(state: ChatState) -> None:
    table = Table(show_header=True, header_style="bold dim", box=None, padding=(0, 2))
    table.add_column("#", style="dim", justify="right")
    table.add_column("Model", style="bold")
    table.add_column("ID", style="cyan")
    table.add_column("Description", style="dim")
    for idx, m in enumerate(state.models, start=1):
        marker = "● " if m.model_id == state.current_model.model_id else "  "
        table.add_row(str(idx), f"{marker}{m.display_name}", m.slug, m.description)
    state.console.print(table)
    state.console.print("[dim]Use /model <number|id|name> to switch.[/dim]")


def _model_name(models: list[ModelOption], model_id: str) -> str:
    return next((m.display_name for m in models if m.model_id == model_id), model_key(model_id))


def _print_usage(console: Console, usage: UsageStore | None, fallback: tuple[str, ...]) -> None:
    if usage is None:
        console.print("[dim]Usage counting is off.[/dim]")
        return
    rows = usage.day()
    if not rows:
        console.print("[dim]No requests today.[/dim]")
    else:
        table = Table(show_header=True, header_style="bold dim", box=None, padding=(0, 2))
        table.add_column("Model (today)", style="bold")
        table.add_column("Requests", justify="right")
        table.add_column("Errors", justify="right", style="dim")
        table.add_column("Quota", style="dim")
        for r in rows:
            if r.exhausted:
                quota = f"[red]used up {format_age(r.quota_hit_at)}[/red]"
            elif r.quota_errors:
                quota = "hit earlier, answering again"
            else:
                quota = ""
            table.add_row(r.model, str(r.requests), str(r.errors + r.quota_errors) if (r.errors or r.quota_errors) else "", quota)
        console.print(table)
    week = usage.history(7)
    totals = [sum(m.values()) for _, m in week]
    if any(totals[:-1]):
        console.print("[dim]Last 7 days: " + " · ".join(f"{d[5:]} {t}" for (d, _), t in zip(week, totals)) + "[/dim]")
    console.print(
        "[dim]Fallback: " + (" → ".join(model_key(m) for m in fallback) or "off")
        + f" · a used-up model is skipped for {usage.cooldown_s / 60:.0f} min[/dim]"
    )


def _fallback_stream(
    client: GeminiEnterpriseClient,
    prompt: str,
    *,
    model_id: str,
    fallback: tuple[str, ...],
    on_switch: Callable[[str, str], None],
    **kwargs,
) -> Iterable[StreamEvent]:
    """``client.stream_message`` that moves down the fallback chain on a quota error."""
    chain = fallback_chain(model_id, fallback, getattr(client, "usage", None))
    current = chain.pop(0)
    if current != model_id:
        on_switch(model_id, current)
    while True:
        started = False
        try:
            for ev in client.stream_message(prompt, model_id=current, **kwargs):
                started = True
                yield ev
            return
        except ApiError as exc:
            if started or not chain or not is_quota_exhausted(exc):
                raise
            nxt = chain.pop(0)
            on_switch(current, nxt)
            current = nxt


def _print_efforts(state: ChatState) -> None:
    table = Table(show_header=True, header_style="bold dim", box=None, padding=(0, 2))
    table.add_column("#", style="dim", justify="right")
    table.add_column("Effort", style="bold")
    table.add_column("ID", style="cyan")
    table.add_column("Description", style="dim")
    for idx, opt in enumerate(EFFORT_LEVELS, start=1):
        marker = "● " if opt.slug == state.effort.slug else "  "
        table.add_row(str(idx), f"{marker}{opt.display_name}", opt.slug, opt.description)
    state.console.print(table)
    state.console.print("[dim]Use /effort <level|number> to switch.[/dim]")


def _print_sessions(state: ChatState) -> None:
    try:
        sessions = state.client.list_sessions(page_size=20)
    except (ApiError, AuthError) as exc:
        state.console.print(f"[red]Error listing sessions:[/red] {escape(str(exc))}")
        return

    state.recent_sessions = sessions
    if not sessions:
        state.console.print("[dim]No recent sessions found.[/dim]")
        return

    table = Table(show_header=True, header_style="bold dim", box=None, padding=(0, 2))
    table.add_column("#", style="dim", justify="right")
    table.add_column("Title", style="bold")
    table.add_column("Session ID", style="cyan")
    table.add_column("Updated", style="dim")
    for idx, s in enumerate(sessions, start=1):
        marker = "● " if s.name == state.session_name else "  "
        updated = s.update_time[:19].replace("T", " ") if s.update_time else ""
        table.add_row(str(idx), f"{marker}{escape(s.display_name)}", s.session_id, updated)
    state.console.print(table)
    state.console.print("[dim]Use /resume <number|session_id> to continue a conversation.[/dim]")


def _resume_session(state: ChatState, arg: str) -> None:
    target = arg.strip()
    if not target:
        _print_sessions(state)
        return

    if target.isdigit():
        idx = int(target) - 1
        if not state.recent_sessions:
            try:
                state.recent_sessions = state.client.list_sessions(page_size=20)
            except (ApiError, AuthError) as exc:
                state.console.print(f"[red]Error:[/red] {escape(str(exc))}")
                return
        if 0 <= idx < len(state.recent_sessions):
            target = state.recent_sessions[idx].session_id
        else:
            state.console.print(f"[yellow]No session #{target}. Run /sessions first.[/yellow]")
            return

    try:
        detail = state.client.get_session(target)
    except (ApiError, AuthError) as exc:
        state.console.print(f"[red]Failed to load session:[/red] {escape(str(exc))}")
        return

    state.session_name = detail.name
    state.session_title = detail.display_name
    state.console.print(
        f"[green]Resumed[/green] [bold]{escape(detail.display_name)}[/bold] "
        f"[dim]({detail.session_id}, {len(detail.turns)} turns)[/dim]"
    )
    for turn in detail.turns[-3:]:
        if turn.user_text:
            state.console.print(f"\n[bold blue]❯[/bold blue] {escape(turn.user_text)}")
        if turn.assistant_text:
            state.console.print(Markdown(turn.assistant_text))


def _handle_slash_command(state: ChatState, line: str) -> bool:
    """Handle a slash command. Returns False if the REPL should exit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q"):
        return False

    if cmd == "/help":
        _print_help(state.console)
        return True

    if cmd == "/clear":
        state.console.clear()
        _render_banner(state)
        return True

    if cmd == "/new":
        state.session_name = None
        state.session_title = ""
        state.console.print("[green]Started a new conversation.[/green]")
        return True

    if cmd == "/model":
        if not arg:
            _print_models(state)
            return True
        matched = resolve_model(arg, state.models)
        if not matched:
            state.console.print(f"[yellow]Unknown model '{escape(arg)}'.[/yellow]")
            _print_models(state)
            return True
        state.current_model = matched
        save_settings(SETTINGS_FILE, model=matched.model_id)
        state.console.print(
            f"[green]Model switched to[/green] [bold]{matched.display_name}[/bold] "
            f"[dim]({matched.slug})[/dim]"
        )
        return True

    if cmd == "/effort":
        if not arg:
            _print_efforts(state)
            return True
        matched = resolve_effort(arg)
        if not matched:
            state.console.print(f"[yellow]Unknown effort level '{escape(arg)}'.[/yellow]")
            _print_efforts(state)
            return True
        state.effort = matched
        save_settings(SETTINGS_FILE, effort=matched.slug)
        state.console.print(
            f"[green]Thinking effort set to[/green] [bold]{matched.display_name}[/bold] "
            f"[dim]({matched.description})[/dim]"
        )
        return True

    if cmd == "/agent":
        state.agent_mode = not state.agent_mode
        if state.agent_mode:
            state.console.print("[green]Agent mode on (read/write/bash tools enabled).[/green]")
        else:
            state.console.print("Agent mode off.")
        return True

    if cmd == "/read-only":
        state.read_only = not state.read_only
        if state.read_only:
            state.console.print("[yellow]Read-only mode on: the agent can read and search, but not edit, write or run commands.[/yellow]")
        else:
            state.console.print("Read-only mode off.")
        return True

    if cmd == "/allow":
        if arg:
            rule = " ".join(arg.split())
            if rule not in state.bash_allow:
                state.bash_allow.append(rule)
                save_settings(SETTINGS_FILE, bash_allow=state.bash_allow)
            state.console.print(f"Saved: commands starting with [bold]{escape(rule)}[/bold] run without asking.")
            state.console.print("[dim]Only plain commands match (no ;, |, >, $() or globs); destructive commands still ask.[/dim]")
            return True
        state.console.print("[bold]Run without asking[/bold] (plain commands only):")
        state.console.print("  built in: " + ", ".join(SAFE_COMMANDS))
        state.console.print("  saved:    " + (escape(", ".join(state.bash_allow)) or "[dim]none (add with /allow <command prefix>)[/dim]"))
        session = sorted(state.session_allow)
        state.console.print("  session:  " + (escape(", ".join(session)) or "[dim]none[/dim]"))
        return True

    if cmd == "/disallow":
        rule = " ".join(arg.split())
        if rule in state.bash_allow:
            state.bash_allow.remove(rule)
            save_settings(SETTINGS_FILE, bash_allow=state.bash_allow)
            state.console.print(f"Removed {escape(rule)}.")
        else:
            state.console.print(f"[yellow]No saved rule {escape(repr(rule))}. /allow lists them.[/yellow]")
        return True

    if cmd == "/usage":
        _print_usage(state.console, getattr(state.client, "usage", None), state.fallback)
        return True

    if cmd == "/fallback":
        if arg:
            value = "" if arg.lower() in ("off", "none") else arg
            ids, unknown = configured_fallback({}, value, state.models)
            if unknown:
                state.console.print(f"[yellow]Unknown model(s): {escape(', '.join(unknown))}[/yellow]")
                return True
            state.fallback = ids
            save_settings(SETTINGS_FILE, fallback=[model_key(m) for m in ids])
        state.console.print(
            "Fallback when quota runs out: "
            + (" → ".join(model_key(m) for m in state.fallback) or "off")
        )
        return True

    if cmd == "/max-steps":
        if arg.isdigit() and int(arg) >= 1:
            state.max_steps = int(arg)
            state.console.print(f"Max steps set to {state.max_steps}.")
        else:
            state.console.print("[yellow]Usage: /max-steps <n>  (n >= 1)[/yellow]")
        return True

    if cmd == "/web":
        state.web_search = not state.web_search
        label = "[green]enabled[/green]" if state.web_search else "[yellow]disabled[/yellow]"
        state.console.print(f"Google Web Search grounding {label}.")
        return True

    if cmd == "/thinking":
        state.show_thinking = not state.show_thinking
        label = "[green]full[/green]" if state.show_thinking else "[dim]compact[/dim]"
        state.console.print(f"Thinking display set to {label}.")
        return True

    if cmd == "/sessions":
        _print_sessions(state)
        return True

    if cmd == "/resume":
        _resume_session(state, arg)
        return True

    if cmd == "/delete":
        if not state.session_name:
            state.console.print("[dim]No active session to delete.[/dim]")
            return True
        try:
            state.client.delete_session(state.session_name)
            state.console.print(f"[green]Deleted session[/green] [dim]{state.session_name}[/dim]")
            state.session_name = None
            state.session_title = ""
        except (ApiError, AuthError) as exc:
            state.console.print(f"[red]Failed to delete session:[/red] {escape(str(exc))}")
        return True

    if cmd in ("/auth", "/login"):
        try:
            if cmd == "/login":
                with state.console.status("[cyan]Reading your login from Ardia…[/cyan]"):
                    auth_state = state.client.auth.login()
            else:
                with state.console.status("[cyan]Refreshing access key…[/cyan]"):
                    auth_state = state.client.auth.refresh()
            state.models = state.client.list_models()
            state.console.print(
                f"[green]Access key refreshed[/green] [dim](expires {auth_state.expiration_time})[/dim]"
            )
            state.console.print(describe_login(auth_state))
        except (AuthError, ApiError) as exc:
            state.console.print(f"[red]{cmd[1:].capitalize()} failed:[/red] {escape(str(exc))}")
        return True

    if cmd == "/logout":
        state.client.auth.logout()
        state.console.print("[green]Logged out.[/green] [dim]Run /login to sign in again.[/dim]")
        return True

    state.console.print(f"[yellow]Unknown command: {escape(cmd)}[/yellow] [dim](try /help)[/dim]")
    return True


def _switch_model(state: ChatState, old: str, new: str) -> None:
    """Quota fallback in the REPL: keep using the fallback model for the rest of the session."""
    state.console.print(
        Text(f"↻ {_model_name(state.models, old)} is out of quota; switched to "
             f"{_model_name(state.models, new)} (/model to change)", style="yellow")
    )
    state.current_model = next((m for m in state.models if m.model_id == new), ModelOption(new, new))


def _stream_turn_interactive(state: ChatState, prompt: str) -> None:
    if not state.session_name:
        with state.console.status("[dim]Creating session…[/dim]"):
            state.session_name = state.client.create_session()

    start = time.monotonic()
    thought_chunks: list[str] = []
    answer_chunks: list[str] = []
    citations: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    interrupted = False

    def _build_renderable(done: bool = False):
        blocks = []
        thought_text = "".join(thought_chunks).strip()
        answer_text = "".join(answer_chunks)

        if not done:
            if not answer_text:
                headline = (
                    _extract_thought_headline(thought_text) if thought_text else "Thinking…"
                )
                blocks.append(Spinner("dots", text=Text(f" {headline}", style="dim cyan")))
            if state.show_thinking and thought_text:
                blocks.append(
                    Panel(
                        Text(thought_text, style="dim"),
                        title="[dim]Thinking[/dim]",
                        border_style="dim",
                        padding=(0, 1),
                    )
                )
        else:
            if state.show_thinking and thought_text:
                blocks.append(
                    Panel(
                        Text(thought_text, style="dim"),
                        title="[dim]Thinking[/dim]",
                        border_style="dim",
                        padding=(0, 1),
                    )
                )

        if answer_text:
            blocks.append(Markdown(answer_text))

        if not blocks:
            return Text("")
        return Group(*blocks)

    state.console.print()
    try:
        with Live(
            _build_renderable(done=False),
            console=state.console,
            refresh_per_second=12,
            vertical_overflow="visible",
        ) as live:
            for ev in _fallback_stream(
                state.client,
                prompt,
                model_id=state.current_model.model_id,
                fallback=state.fallback,
                on_switch=lambda old, new: _switch_model(state, old, new),
                session_name=state.session_name,
                web_search=state.web_search,
                effort=state.effort,
            ):
                if ev.kind == "session" and ev.session_name:
                    state.session_name = ev.session_name
                elif ev.kind == "thought":
                    thought_chunks.append(ev.text)
                    live.update(_build_renderable(done=False))
                elif ev.kind == "text":
                    answer_chunks.append(ev.text)
                    live.update(_build_renderable(done=False))
                elif ev.kind == "citation":
                    if ev.url and ev.url not in seen_urls:
                        seen_urls.add(ev.url)
                        citations.append((ev.title or ev.url, ev.url))
                elif ev.kind == "error":
                    raise ApiError(ev.text)
            live.update(_build_renderable(done=True))
    except KeyboardInterrupt:
        interrupted = True

    elapsed = time.monotonic() - start

    if citations:
        state.console.print("\n[dim bold]Sources[/dim bold]")
        for i, (title, url) in enumerate(citations[:8], start=1):
            state.console.print(f"  [dim]{i}. {escape(title)} — {escape(url)}[/dim]")

    if not answer_chunks and not interrupted:
        state.console.print("[yellow](No text returned by Gemini Enterprise)[/yellow]")

    effort_note = f" · effort: {state.effort.slug}" if state.effort.slug != "auto" else ""
    status_note = " · interrupted" if interrupted else ""
    state.console.print(
        f"[dim]{state.current_model.display_name}{effort_note} · {elapsed:.1f}s{status_note}[/dim]\n"
    )


def _run_oneshot(
    client: GeminiEnterpriseClient,
    console: Console,
    prompt: str,
    *,
    model: ModelOption,
    effort: EffortOption,
    session_name: str | None,
    web_search: bool,
    show_thinking: bool,
    keep_session: bool,
    fallback: tuple[str, ...] = (),
) -> int:
    created_temp = False
    active_session = session_name
    if not active_session:
        active_session = client.create_session()
        created_temp = not keep_session

    is_tty = sys.stdout.isatty()
    try:
        if is_tty:
            state = ChatState(
                client=client,
                console=console,
                current_model=model,
                effort=effort,
                session_name=active_session,
                web_search=web_search,
                show_thinking=show_thinking,
                fallback=fallback,
            )
            _stream_turn_interactive(state, prompt)
        else:
            def note_switch(old: str, new: str) -> None:
                sys.stderr.write(f"[fallback] {model_key(old)} is out of quota; using {model_key(new)}\n")
                sys.stderr.flush()

            for ev in _fallback_stream(
                client,
                prompt,
                model_id=model.model_id,
                fallback=fallback,
                on_switch=note_switch,
                session_name=active_session,
                web_search=web_search,
                effort=effort,
            ):
                if ev.kind == "thought" and show_thinking:
                    sys.stderr.write(ev.text)
                    sys.stderr.flush()
                elif ev.kind == "text":
                    sys.stdout.write(ev.text)
                    sys.stdout.flush()
                elif ev.kind == "error":
                    raise ApiError(ev.text)
            sys.stdout.write("\n")
            sys.stdout.flush()
        return 0
    finally:
        if created_temp and active_session:
            try:
                client.delete_session(active_session)
            except Exception:
                pass


def _visible(text: str) -> str:
    """Show control and text-direction characters as escapes.

    The model writes this text: a raw carriage return or ANSI code could hide part of the
    command the user is asked to approve.
    """
    return "".join(
        ch if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs")
        else ch.encode("unicode_escape").decode("ascii")
        for ch in text
    )


PREVIEW_LINES = 20


def _change_preview(call: ToolCall) -> str:
    """The text an edit removes and adds, or the start of a written file."""
    if call.name == "edit":
        old, new = call.args.get("old_string"), call.args.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str):
            return ""
        lines = [
            ln for ln in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=1)
            if not ln.startswith(("---", "+++", "@@"))
        ]
    elif call.name == "write" and isinstance(call.args.get("content"), str):
        lines = ["+" + ln for ln in call.args["content"].splitlines()]
    else:
        return ""
    shown = ["  " + _visible(ln[:200]) for ln in lines[:PREVIEW_LINES]]
    if len(lines) > PREVIEW_LINES:
        shown.append(f"  … {len(lines) - PREVIEW_LINES} more lines")
    return "".join(ln + "\n" for ln in shown)


def _describe_call(call: ToolCall) -> str:
    if call.name == "bash":
        return f"bash: {_visible(str(call.args.get('command', '')))}"
    if call.name == "edit":
        old = call.args.get("old_string", "")
        new = call.args.get("new_string", "")
        old_n = len(old.splitlines()) if isinstance(old, str) else 0
        new_n = len(new.splitlines()) if isinstance(new, str) else 0
        every = " (all occurrences)" if call.args.get("replace_all") is True else ""
        return f"edit {_visible(str(call.args.get('path', '')))} (-{old_n} +{new_n} lines){every}"
    content = call.args.get("content", "")
    size = len(content.encode("utf-8", "replace")) if isinstance(content, str) else 0
    return f"write {_visible(str(call.args.get('path', '')))} ({size} bytes)"


def _make_approver() -> Callable[[ToolCall, str], bool | str]:
    """Ask on the terminal before running edit/write/bash; deny when there is no TTY.

    Answers: y = once, a = always for this session, anything else = deny.
    """

    def approve(call: ToolCall, warning: str = "") -> bool | str:
        if not sys.stdin.isatty():
            return False
        sys.stderr.write(_describe_call(call) + "\n" + _change_preview(call))
        if warning:
            sys.stderr.write(f"\033[31m⚠ {_visible(warning)}\033[0m\n")
            sys.stderr.write("Allow? [y/N] ")
        else:
            scope = "this exact command" if call.name == "bash" else f"every {call.name}"
            sys.stderr.write(f"Allow? [y/N/a] (a = always allow {scope} this session) ")
        sys.stderr.flush()
        try:
            answer = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            sys.stderr.write("\n")
            return False
        if answer.startswith("a") and not warning:
            return "always"
        return answer.startswith("y")

    return approve


def _make_agent_renderer(console: Console, interactive: bool) -> Callable[[StreamEvent], None]:
    def render(ev: StreamEvent) -> None:
        if interactive:
            if ev.kind in ("agent_retry", "agent_fallback"):
                console.print(Text("↻ " + ev.text, style="yellow"))
                return
            prefix = "→ " if ev.kind == "agent_tool" else ""
            console.print(Text(prefix + ev.text, style="dim"))
        else:
            label = ev.kind.removeprefix("agent_")
            sys.stderr.write(f"[{label}] {ev.text}\n")
            sys.stderr.flush()

    return render


def _new_transcript(enabled: bool) -> Transcript | None:
    return Transcript.create(TRANSCRIPT_DIR) if enabled else None


def _short_path(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def _stream_agent_turn(state: ChatState, prompt: str) -> None:
    if not state.session_name:
        with state.console.status("[dim]Creating session…[/dim]"):
            state.session_name = state.client.create_session()

    files = load_context_files(Path.cwd()) if state.context_files else []
    instructions = render_context(files)
    already_sent = state.instructions_sent == (state.session_name, instructions)
    config = AgentConfig(
        cwd=os.getcwd(),
        instructions="" if already_sent else instructions,
        max_steps=state.max_steps,
        auto_approve=False,
        web_search=state.web_search,
        model_id=state.current_model.model_id,
        effort=state.effort,
        read_only=state.read_only,
        bash_allow=tuple(state.bash_allow),
        session_allow=state.session_allow,
        fallback=state.fallback,
    )
    start = time.monotonic()
    transcript = _new_transcript(state.save_transcripts)
    state.console.print()
    if files and not already_sent:
        state.console.print(Text("Following " + ", ".join(f.label for f in files), style="dim"))
    try:
        result = run_agent_turn(
            state.client,
            prompt,
            config=config,
            session_name=state.session_name,
            approve=_make_approver(),
            on_event=_make_agent_renderer(state.console, interactive=True),
            transcript=transcript,
        )
    except KeyboardInterrupt:
        state.console.print("[dim]Agent turn interrupted.[/dim]\n")
        return
    finally:
        if transcript is not None:
            transcript.close()
    state.instructions_sent = (state.session_name, instructions)
    if result.model_id != state.current_model.model_id:
        # Quota fallback happened: stay on the model that worked for the rest of the session.
        state.current_model = next(
            (m for m in state.models if m.model_id == result.model_id), ModelOption(result.model_id, result.model_id)
        )
    if result.final_text.strip():
        state.console.print(Markdown(result.final_text))
    elapsed = time.monotonic() - start
    footer = Text(
        f"{state.current_model.display_name} · agent · {result.steps} steps · "
        f"{len(result.tool_calls)} tool calls · {elapsed:.1f}s",
        style="dim",
    )
    if transcript is not None:
        footer.append(f" · log {_short_path(transcript.path)}", style="dim")
    state.console.print(footer)
    state.console.print()


def _run_agent_oneshot(
    client: GeminiEnterpriseClient,
    console: Console,
    prompt: str,
    *,
    config: AgentConfig,
    session_name: str | None,
    keep_session: bool,
    save_transcript: bool = True,
) -> int:
    created_temp = False
    active_session = session_name
    if not active_session:
        active_session = client.create_session()
        created_temp = not keep_session

    is_tty = sys.stdout.isatty()
    transcript = _new_transcript(save_transcript)
    try:
        result = run_agent_turn(
            client,
            prompt,
            config=config,
            session_name=active_session,
            approve=_make_approver(),
            on_event=_make_agent_renderer(console, interactive=is_tty),
            transcript=transcript,
        )
        if transcript is not None:
            sys.stderr.write(f"[transcript] {transcript.path}\n")
            sys.stderr.flush()
        if is_tty:
            console.print(Markdown(result.final_text))
        else:
            sys.stdout.write(result.final_text + "\n")
            sys.stdout.flush()
        return 0
    finally:
        if transcript is not None:
            transcript.close()
        if created_temp and active_session:
            try:
                client.delete_session(active_session)
            except Exception:
                pass


TOOLBAR_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "noreverse bg:default",
        "tb.agent": "ansiyellow bold",
        "tb.plain": "ansibrightblack bold",
        "tb.dim": "ansibrightblack",
        "tb.on": "ansigreen",
        "tb.effort": "ansicyan",
        "tb.quota": "ansired",
    }
)


def _toolbar_text(state: ChatState, width: int) -> FormattedText:
    """Claude Code-style status line: mode on the left, model and effort on the right."""
    if state.agent_mode:
        mode = [("class:tb.agent", "▸▸ agent mode on" + (" (read-only)" if state.read_only else ""))]
    else:
        mode = [("class:tb.plain", "▸▸ plain chat")]
    web_style = "class:tb.on" if state.web_search else "class:tb.dim"
    seconds_left = _login_seconds_left(state.client)
    if login_warning(seconds_left):
        minutes = max(0, round(seconds_left / 60))
        mode.append(("class:tb.quota", f" · login ends in {minutes} min" if minutes else " · login ended"))
    left = mode + [
        ("class:tb.dim", " (shift+tab to toggle) · web "),
        (web_style, "on" if state.web_search else "off"),
    ]
    effort_style = "class:tb.dim" if state.effort.slug == "auto" else "class:tb.effort"
    usage = getattr(state.client, "usage", None)
    count = []
    if usage is not None:
        mid = state.current_model.model_id
        if usage.is_exhausted(mid):
            count = [("class:tb.quota", "quota used up"), ("class:tb.dim", " · ")]
        else:
            count = [("class:tb.dim", f"{usage.requests_today(mid)} today · ")]
    right = [
        ("class:tb.dim", f"{state.current_model.display_name} · "),
        *count,
        (effort_style, f"◐ {state.effort.slug}"),
        ("class:tb.dim", " · /effort"),
    ]
    used = sum(len(t) for _, t in left) + sum(len(t) for _, t in right)
    gap = max(2, width - used - 1)
    return FormattedText(left + [("", " " * gap)] + right)


def _make_toolbar(state: ChatState) -> Callable[[], FormattedText]:
    def toolbar() -> FormattedText:
        app = get_app_or_none()
        width = app.output.get_size().columns if app else 80
        return _toolbar_text(state, width)

    return toolbar


def _make_key_bindings(state: ChatState | None = None) -> KeyBindings:
    kb = KeyBindings()

    if state is not None:

        @kb.add("s-tab")
        def _toggle_agent(event) -> None:
            state.agent_mode = not state.agent_mode
            event.app.invalidate()

    @kb.add("escape", "enter")
    def _insert_newline(event) -> None:
        event.current_buffer.insert_text("\n")

    @kb.add("enter")
    def _submit(event) -> None:
        buf = event.current_buffer
        if buf.complete_state and buf.complete_state.current_completion:
            buf.apply_completion(buf.complete_state.current_completion)
        else:
            buf.validate_and_handle()

    return kb


def _saved_bash_allow(saved: dict) -> list[str]:
    rules = saved.get("bash_allow")
    return [r for r in rules if isinstance(r, str) and r.strip()] if isinstance(rules, list) else []


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ge",
        description="Claude Code-style CLI for Gemini Enterprise via AiPass.",
        epilog="`ge login` saves your Gemini Enterprise login from Ardia (about once a day); "
        "`ge logout` forgets it.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Optional prompt for one-shot mode (omit to start interactive chat), "
        "or `login` / `logout`.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="prompt_flag",
        help="Run a single prompt non-interactively and exit.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="",
        help="Model ID or alias (e.g. neon, hydrogen, carbon, argon, 3.8-flash, 3.5-flash, 3.1-pro, auto).",
    )
    parser.add_argument(
        "-e",
        "--effort",
        default="",
        help="Thinking effort level (auto, off, minimal, low, medium, high).",
    )
    parser.add_argument(
        "-s",
        "--session",
        default=None,
        help="Resume an existing Gemini Enterprise session ID.",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Disable Google Web Search grounding.",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="Display Gemini's full thinking trace.",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep the server session after a one-shot query instead of deleting it.",
    )
    parser.add_argument(
        "--refresh-auth",
        action="store_true",
        help="Fetch a new access key before starting (uses the saved login; no browser needed).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available Gemini Enterprise models and exit.",
    )
    parser.add_argument(
        "--agent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Agent mode: let Gemini use local read/write/bash tools (default on; "
        "--no-agent for plain chat).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Agent mode: run write and bash without confirmation.",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Agent mode: only read, grep and glob; never edit, write or run commands.",
    )
    parser.add_argument(
        "--no-context-files",
        action="store_true",
        help="Agent mode: don't load the project's AGENTS.md / CLAUDE.md.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help="Agent mode: maximum model turns per task (default 12).",
    )
    parser.add_argument(
        "--fallback",
        default=None,
        metavar="MODELS",
        help="Comma-separated models to switch to when the model's daily quota runs out "
        '(default: saved /fallback, else neon,3.5-flash; "" disables).',
    )
    parser.add_argument(
        "--usage",
        action="store_true",
        help="Show today's requests per model and quota state, then exit.",
    )
    parser.add_argument(
        "--no-transcript",
        action="store_true",
        help="Agent mode: don't save a JSONL transcript of each task "
        "(default: ~/.cache/aipass-cli/transcripts/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.agent and args.max_steps < 1:
        console.print("[red]Error:[/red] --max-steps must be >= 1")
        return 2

    auth_manager = AuthManager(cache_path=AUTH_CACHE_FILE)
    if not args.prompt_flag and args.prompt in ("login", "logout"):
        if args.prompt == "logout":
            auth_manager.logout()
            console.print("[green]Logged out.[/green] [dim]Run `ge login` to sign in again.[/dim]")
            return 0
        try:
            with console.status("[cyan]Reading your login from Ardia…[/cyan]"):
                auth_state = auth_manager.login()
        except AuthError as exc:
            console.print(f"[red]Login failed:[/red] {escape(str(exc))}")
            return 1
        console.print(describe_login(auth_state))
        return 0 if auth_state.has_login else 1

    try:
        with GeminiEnterpriseClient(auth_manager=auth_manager, usage=UsageStore()) as client:
            if args.usage:
                _print_usage(console, client.usage, configured_fallback(
                    load_settings(SETTINGS_FILE), args.fallback, DEFAULT_MODELS)[0])
                return 0
            if args.refresh_auth:
                client.auth.refresh()
            else:
                client.auth.get_state()

            warning = login_warning(_login_seconds_left(client))
            if warning:
                sys.stderr.write(f"[login] {warning}\n")

            models = client.list_models()
            saved = load_settings(SETTINGS_FILE)
            selected_model = next(
                (m for m in models if m.model_id == saved.get("model")), models[0]
            )
            if args.model:
                resolved = resolve_model(args.model, models)
                if not resolved:
                    console.print(f"[red]Unknown model:[/red] {escape(args.model)}")
                    console.print(
                        "[dim]Available:[/dim] " + ", ".join(m.slug for m in models)
                    )
                    return 2
                selected_model = resolved

            selected_effort = next(
                (opt for opt in EFFORT_LEVELS if opt.slug == saved.get("effort")),
                EFFORT_LEVELS[0],
            )
            if args.effort:
                resolved_effort = resolve_effort(args.effort)
                if not resolved_effort:
                    console.print(f"[red]Unknown effort level:[/red] {escape(args.effort)}")
                    console.print(
                        "[dim]Available:[/dim] "
                        + ", ".join(opt.slug for opt in EFFORT_LEVELS)
                    )
                    return 2
                selected_effort = resolved_effort

            fallback, unknown = configured_fallback(saved, args.fallback, models)
            if unknown:
                console.print(f"[yellow]Unknown fallback model(s) ignored:[/yellow] {escape(', '.join(unknown))}")

            if args.list_models:
                tmp_state = ChatState(
                    client=client,
                    console=console,
                    models=models,
                    current_model=selected_model,
                )
                _print_models(tmp_state)
                return 0

            # Build one-shot prompt from positional/-p and optional piped stdin
            prompt_text = args.prompt_flag or args.prompt or ""
            stdin_text = ""
            if not sys.stdin.isatty():
                stdin_text = sys.stdin.read().strip()

            if prompt_text or stdin_text:
                combined = (
                    f"{prompt_text}\n\n{stdin_text}".strip()
                    if (prompt_text and stdin_text)
                    else (prompt_text or stdin_text)
                )
                session_full_name = None
                if args.session:
                    detail = client.get_session(args.session)
                    session_full_name = detail.name
                if args.agent:
                    files = [] if args.no_context_files else load_context_files(Path.cwd())
                    if files:
                        sys.stderr.write(f"[context] {', '.join(f.label for f in files)}\n")
                    agent_config = AgentConfig(
                        cwd=os.getcwd(),
                        instructions=render_context(files),
                        max_steps=args.max_steps,
                        auto_approve=args.yes,
                        web_search=not args.no_web,
                        model_id=selected_model.model_id,
                        effort=selected_effort,
                        read_only=args.read_only,
                        bash_allow=tuple(_saved_bash_allow(saved)),
                        fallback=fallback,
                    )
                    return _run_agent_oneshot(
                        client,
                        console,
                        combined,
                        config=agent_config,
                        session_name=session_full_name,
                        keep_session=args.keep_session,
                        save_transcript=not args.no_transcript,
                    )
                return _run_oneshot(
                    client,
                    console,
                    combined,
                    model=selected_model,
                    effort=selected_effort,
                    session_name=session_full_name,
                    web_search=not args.no_web,
                    show_thinking=args.show_thinking,
                    keep_session=args.keep_session,
                    fallback=fallback,
                )

            # Interactive REPL
            state = ChatState(
                client=client,
                console=console,
                models=models,
                current_model=selected_model,
                effort=selected_effort,
                web_search=not args.no_web,
                show_thinking=args.show_thinking,
                agent_mode=args.agent,
                save_transcripts=not args.no_transcript,
                read_only=args.read_only,
                bash_allow=_saved_bash_allow(saved),
                fallback=fallback,
                context_files=not args.no_context_files,
            )

            if args.session:
                _resume_session(state, args.session)

            _render_banner(state)

            HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            HISTORY_FILE.touch(mode=0o600)
            HISTORY_FILE.chmod(0o600)  # holds your prompts; older versions left it readable
            prompt_session: PromptSession[str] = PromptSession(
                history=FileHistory(str(HISTORY_FILE)),
                completer=SlashCompleter(lambda: state.models),
                complete_while_typing=True,
                key_bindings=_make_key_bindings(state),
                bottom_toolbar=_make_toolbar(state),
                style=TOOLBAR_STYLE,
                multiline=True,
            )

            while True:
                try:
                    user_input = prompt_session.prompt(
                        HTML("<ansibrightcyan><b>❯ </b></ansibrightcyan>"),
                        prompt_continuation=HTML("<ansibrightblack>· </ansibrightblack>"),
                    )
                except KeyboardInterrupt:
                    console.print("[dim]Press Ctrl+D or type /exit to quit.[/dim]")
                    continue
                except EOFError:
                    console.print("[dim]Bye![/dim]")
                    return 0

                text = user_input.strip()
                if not text:
                    continue

                if text.startswith("/"):
                    if not _handle_slash_command(state, text):
                        console.print("[dim]Bye![/dim]")
                        return 0
                    continue

                try:
                    if state.agent_mode:
                        _stream_agent_turn(state, text)
                    else:
                        _stream_turn_interactive(state, text)
                except (ApiError, AuthError, AgentError) as exc:
                    console.print(f"[red]Error:[/red] {escape(str(exc))}\n")

    except (AuthError, ApiError, AgentError) as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
