"""JSON and minimal YAML config loading for sonify renders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    suffix = target.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        data = parse_simple_yaml(text)
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return data


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse a flat or one-level nested YAML mapping used by --config."""
    root: dict[str, Any] = {}
    current: dict[str, Any] | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if ":" not in line:
            raise ValueError(f"invalid YAML line: {raw}")
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if indent == 0:
            if value == "":
                current = {}
                root[key] = current
            else:
                root[key] = _coerce(value)
                current = None
        else:
            if current is None:
                raise ValueError("nested YAML value without a parent key")
            current[key] = _coerce(value)
    return root


def _coerce(value: str) -> Any:
    if value in {"true", "True", "yes"}:
        return True
    if value in {"false", "False", "no"}:
        return False
    if value in {"null", "None", "~"}:
        return None
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except ValueError:
        return value
