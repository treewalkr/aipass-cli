"""Model catalog for Gemini Enterprise."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelOption:
    model_id: str  # Empty string means Auto
    display_name: str
    description: str = ""
    label: str = ""

    @property
    def slug(self) -> str:
        return self.model_id or "auto"


DEFAULT_MODELS: list[ModelOption] = [
    ModelOption("", "Auto", "We choose the best fit", "Auto"),
    ModelOption("gemini-4-neon", "Gemini 4 Neon", "Gemini 4 Neon model", "4 Neon"),
    ModelOption("gemini-4-hydrogen", "Gemini 4 Hydrogen", "Gemini 4 Hydrogen model", "4 Hydrogen"),
    ModelOption("gemini-4-carbon", "Gemini 4 Carbon", "Gemini 4 Carbon model", "4 Carbon"),
    ModelOption("gemini-4-argon", "Gemini 4 Argon", "Gemini 4 Argon model", "4 Argon"),
    ModelOption("gemini-3.8-flash", "Gemini 3.8 Flash", "Frontier intelligence built for speed", "3.8 Flash"),
    ModelOption("gemini-3.5-flash", "Gemini 3.5 Flash", "Frontier intelligence built for speed", "3.5 Flash"),
    ModelOption("gemini-3.1-pro-preview", "Gemini 3.1 Pro · Preview", "Gemini 3.1 Pro preview", "3.1 Pro"),
]


def parse_models_from_widget_config(config_payload: dict[str, Any]) -> list[ModelOption]:
    """Extract resolved model options from a ``lookupWidgetConfig`` response."""
    found: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "resolvedModels" in node and isinstance(node["resolvedModels"], list):
                found.extend(x for x in node["resolvedModels"] if isinstance(x, dict))
                return
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(config_payload)
    if not found:
        return list(DEFAULT_MODELS)

    models: list[ModelOption] = []
    seen: set[str] = set()
    for item in found:
        model_id = str(item.get("modelId") or "")
        if model_id in seen:
            continue
        seen.add(model_id)
        display_name = str(item.get("displayName") or model_id or "Auto")
        description = str(item.get("description") or "")
        label = str(item.get("label") or display_name)
        models.append(
            ModelOption(
                model_id=model_id,
                display_name=display_name,
                description=description,
                label=label,
            )
        )
    return models or list(DEFAULT_MODELS)


def resolve_model(query: str, catalog: list[ModelOption]) -> ModelOption | None:
    """Match a model by index (1-based), exact id, alias, or substring."""
    q = query.strip().lower()
    if not q:
        return None
    if q.isdigit():
        idx = int(q) - 1
        if 0 <= idx < len(catalog):
            return catalog[idx]
    if q == "auto":
        for m in catalog:
            if m.model_id == "":
                return m
    for m in catalog:
        if q in (m.model_id.lower(), m.display_name.lower(), m.label.lower()):
            return m
    for m in catalog:
        if q in m.model_id.lower() or q in m.display_name.lower() or q in m.label.lower():
            return m
    return None


@dataclass(frozen=True)
class EffortOption:
    slug: str
    display_name: str
    description: str
    thinking_level: str | None = None
    thinking_budget: int | None = None

    def to_thinking_config(self) -> dict[str, Any] | None:
        if self.thinking_budget is not None:
            return {"thinkingBudget": self.thinking_budget}
        if self.thinking_level is not None:
            return {"thinkingLevel": self.thinking_level}
        return None


EFFORT_LEVELS: list[EffortOption] = [
    EffortOption("auto", "Auto", "Model default thinking behavior"),
    EffortOption("off", "Off", "Disable thinking (thinkingBudget=0)", thinking_budget=0),
    EffortOption("minimal", "Minimal", "Minimal thinking (Flash models)", thinking_level="MINIMAL"),
    EffortOption("low", "Low", "Light reasoning, faster responses", thinking_level="LOW"),
    EffortOption("medium", "Medium", "Balanced reasoning depth", thinking_level="MEDIUM"),
    EffortOption("high", "High", "Deep reasoning, slower responses", thinking_level="HIGH"),
]

_EFFORT_ALIASES: dict[str, str] = {
    "default": "auto",
    "none": "off",
    "disable": "off",
    "disabled": "off",
    "min": "minimal",
    "med": "medium",
}


def resolve_effort(query: str) -> EffortOption | None:
    """Match an effort level by 1-based index, exact name, alias, or unique prefix."""
    q = query.strip().lower()
    if not q:
        return None
    if q.isdigit():
        idx = int(q) - 1
        if 0 <= idx < len(EFFORT_LEVELS):
            return EFFORT_LEVELS[idx]
        return None

    canonical = _EFFORT_ALIASES.get(q, q)
    for opt in EFFORT_LEVELS:
        if canonical == opt.slug:
            return opt

    prefix_matches = [opt for opt in EFFORT_LEVELS if opt.slug.startswith(canonical)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    return None


def build_thinking_config(effort: str | EffortOption | None) -> dict[str, Any] | None:
    """Convert an effort slug or EffortOption into a Discovery Engine thinkingConfig dict."""
    if effort is None:
        return None
    if isinstance(effort, EffortOption):
        return effort.to_thinking_config()
    q = effort.strip().lower()
    if not q or q in ("auto", "default"):
        return None
    resolved = resolve_effort(q)
    if resolved is None:
        raise ValueError(
            f"Unknown effort level '{effort}'. Choose from: "
            + ", ".join(opt.slug for opt in EFFORT_LEVELS)
        )
    return resolved.to_thinking_config()

