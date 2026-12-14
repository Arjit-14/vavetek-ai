"""Scene loading, session persistence, result schema validation, and JSONL logging."""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "schema" / "result.schema.json"
DEFAULT_LOGS_DIR = PROJECT_ROOT / "logs"

MAX_ATTEMPTS: int = 12


class MalformedInputError(ValueError):
    """Raised when a scene JSON or constraint update is malformed."""


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _validate_point(val: Any, name: str) -> list[float]:
    if not isinstance(val, list) or len(val) != 3 or not all(_is_finite_number(v) for v in val):
        raise MalformedInputError(f"Field '{name}' must be a list of 3 finite numbers.")
    return [float(v) for v in val]


def validate_scene_dict(data: Any) -> dict[str, Any]:
    """Validate and normalize a scene dictionary. Raises MalformedInputError on invalid input."""
    if not isinstance(data, dict):
        raise MalformedInputError("Scene JSON must be a JSON object.")

    required_fields = (
        "id",
        "bounds",
        "start",
        "goal",
        "max_altitude",
        "max_distance",
        "clearance",
        "obstacles",
    )
    missing = [f for f in required_fields if f not in data]
    if missing:
        raise MalformedInputError(f"Scene JSON missing required field(s): {', '.join(missing)}.")

    scene_id = data["id"]
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise MalformedInputError("Field 'id' must be a non-empty string.")

    bounds = data["bounds"]
    if not isinstance(bounds, dict) or "min" not in bounds or "max" not in bounds:
        raise MalformedInputError("Field 'bounds' must be an object with 'min' and 'max'.")
    bmin = _validate_point(bounds["min"], "bounds.min")
    bmax = _validate_point(bounds["max"], "bounds.max")
    if any(bmin[i] > bmax[i] for i in range(3)):
        raise MalformedInputError("bounds.min must be <= bounds.max on all axes.")

    start = _validate_point(data["start"], "start")
    goal = _validate_point(data["goal"], "goal")

    if not _is_finite_number(data["max_altitude"]):
        raise MalformedInputError("Field 'max_altitude' must be a finite number.")
    max_altitude = float(data["max_altitude"])

    if not _is_finite_number(data["max_distance"]) or float(data["max_distance"]) <= 0:
        raise MalformedInputError("Field 'max_distance' must be a positive finite number.")
    max_distance = float(data["max_distance"])

    if not _is_finite_number(data["clearance"]) or float(data["clearance"]) < 0:
        raise MalformedInputError("Field 'clearance' must be a non-negative finite number.")
    clearance = float(data["clearance"])

    raw_obs = data["obstacles"]
    if not isinstance(raw_obs, list):
        raise MalformedInputError("Field 'obstacles' must be a list.")

    obstacles: list[dict[str, Any]] = []
    for idx, obs in enumerate(raw_obs):
        if not isinstance(obs, dict):
            raise MalformedInputError(f"Obstacle at index {idx} must be an object.")
        if "id" not in obs or not isinstance(obs["id"], str) or not obs["id"].strip():
            raise MalformedInputError(f"Obstacle at index {idx} missing non-empty string 'id'.")
        if "min" not in obs or "max" not in obs:
            raise MalformedInputError(f"Obstacle '{obs['id']}' missing 'min' or 'max'.")
        omin = _validate_point(obs["min"], f"obstacles[{idx}].min")
        omax = _validate_point(obs["max"], f"obstacles[{idx}].max")
        if any(omin[i] > omax[i] for i in range(3)):
            raise MalformedInputError(f"Obstacle '{obs['id']}' has min > max.")
        obstacles.append({"id": obs["id"], "min": omin, "max": omax})

    preference = data.get("preference", "shortest")
    if preference not in ("shortest", "clearance"):
        raise MalformedInputError(
            f"Field 'preference' must be 'shortest' or 'clearance', got '{preference}'."
        )

    return {
        "id": scene_id,
        "bounds": {"min": bmin, "max": bmax},
        "start": start,
        "goal": goal,
        "max_altitude": max_altitude,
        "max_distance": max_distance,
        "clearance": clearance,
        "obstacles": obstacles,
        "preference": preference,
    }


def load_and_validate_scene(scene_path: str | Path) -> dict[str, Any]:
    """Load a scene JSON file from disk and validate its structure."""
    path = Path(scene_path)
    if not path.exists() or not path.is_file():
        raise MalformedInputError(f"Scene file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise MalformedInputError(f"Failed to parse scene JSON '{path}': {exc}") from exc
    return validate_scene_dict(data)


def resolve_case_scene_path(case_ref: str, base_scene_path: str | Path) -> Path:
    """Resolve references like 'Case B', 'case_b', or 'B' to a file in the folder of --scene."""
    base_dir = Path(base_scene_path).resolve().parent
    cleaned = case_ref.strip()

    # Direct file path check
    direct = Path(cleaned)
    if direct.exists() and direct.is_file():
        return direct
    in_base = base_dir / cleaned
    if in_base.exists() and in_base.is_file():
        return in_base

    # Normalize patterns like "Case B", "case b", "case_b", "B"
    m = re.match(r"^(?:case[\s_-]*)?([a-zA-Z0-9_-]+)(?:\.json)?$", cleaned, flags=re.IGNORECASE)
    if m:
        token = m.group(1).lower()
        candidates = [
            base_dir / f"case_{token}.json",
            base_dir / f"{token}.json",
        ]
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand

    raise MalformedInputError(
        f"Could not resolve scene/case reference '{case_ref}' in folder '{base_dir}'."
    )


def load_session(session_path: str | Path) -> dict[str, Any] | None:
    """Load an existing session JSON file, or return None if it does not exist."""
    path = Path(session_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MalformedInputError(f"Failed to parse session JSON '{path}': {exc}") from exc
    if not isinstance(data, dict) or "scene" not in data:
        raise MalformedInputError(f"Malformed session file '{path}': missing 'scene' key.")
    data["scene"] = validate_scene_dict(data["scene"])
    return data


def save_session(
    session_path: str | Path,
    scene: dict[str, Any],
    history_entry: dict[str, Any] | None = None,
    existing_history: list[dict[str, Any]] | None = None,
) -> None:
    """Persist current scene constraints and request history to session JSON."""
    path = Path(session_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    history = list(existing_history or [])
    if history_entry is not None:
        history.append(history_entry)
    payload = {
        "scene": scene,
        "history": history,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def apply_constraint_updates(
    scene: dict[str, Any],
    updates: dict[str, Any],
    base_scene_path: str | Path,
) -> dict[str, Any]:
    """Return a new validated scene with only the requested constraint updates applied."""
    updated = copy.deepcopy(scene)

    if updates.get("obstacles_from_case"):
        ref_path = resolve_case_scene_path(str(updates["obstacles_from_case"]), base_scene_path)
        ref_scene = load_and_validate_scene(ref_path)
        updated["obstacles"] = copy.deepcopy(ref_scene["obstacles"])
        updated["id"] = ref_scene["id"]

    if updates.get("obstacles") is not None:
        updated["obstacles"] = copy.deepcopy(updates["obstacles"])

    if updates.get("add_obstacles"):
        existing_ids = {o["id"] for o in updated["obstacles"]}
        for new_obs in updates["add_obstacles"]:
            if new_obs.get("id") in existing_ids:
                updated["obstacles"] = [
                    new_obs if o["id"] == new_obs["id"] else o for o in updated["obstacles"]
                ]
            else:
                updated["obstacles"].append(new_obs)
                existing_ids.add(new_obs.get("id"))

    if updates.get("remove_obstacle_ids"):
        remove_set = set(updates["remove_obstacle_ids"])
        updated["obstacles"] = [o for o in updated["obstacles"] if o["id"] not in remove_set]

    for field in ("max_altitude", "max_distance", "clearance", "preference", "start", "goal"):
        if updates.get(field) is not None:
            updated[field] = updates[field]

    return validate_scene_dict(updated)


def build_constraints_applied(scene: dict[str, Any]) -> dict[str, Any]:
    """Build the exact `constraints_applied` object required by result.schema.json."""
    return {
        "start": list(scene["start"]),
        "goal": list(scene["goal"]),
        "max_altitude": scene["max_altitude"],
        "max_distance": scene["max_distance"],
        "clearance": scene["clearance"],
        "obstacle_ids": [str(o["id"]) for o in scene.get("obstacles", [])],
    }


def build_result(
    *,
    scene_id: str,
    request: str,
    status: str,
    preference: str | None,
    constraints_applied: dict[str, Any] | None,
    routes: list[dict[str, Any]],
    recommended_route_id: str | None,
    attempts: int,
    explanation: str,
    rejected_routes: list[dict[str, Any]] | None = None,
    shortfall: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a schema-compliant result dictionary."""
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "scene_id": scene_id or "unknown",
        "request": request,
        "status": status,
        "preference": preference,
        "constraints_applied": constraints_applied,
        "routes": routes,
        "recommended_route_id": recommended_route_id,
        "attempts": max(0, min(int(attempts), MAX_ATTEMPTS)),
        "max_attempts": MAX_ATTEMPTS,
        "explanation": explanation,
    }
    if rejected_routes:
        result["rejected_routes"] = rejected_routes
    if shortfall is not None:
        result["shortfall"] = shortfall
    if error is not None:
        result["error"] = error
    return result


def validate_result_schema(
    result: dict[str, Any],
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> list[str]:
    """Validate result dict against result.schema.json. Returns list of error messages (empty if valid)."""
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    return [f"{list(err.path)}: {err.message}" for err in validator.iter_errors(result)]


def write_result(
    out_path: str | Path,
    result: dict[str, Any],
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> None:
    """Validate `result` against result.schema.json and write formatted JSON to `out_path`."""
    errors = validate_result_schema(result, schema_path=schema_path)
    if errors:
        raise ValueError("Result failed schema validation:\n" + "\n".join(errors))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


_SECRET_PATTERNS = [
    re.compile(r"AQ\.[A-Za-z0-9._-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{12,}", flags=re.IGNORECASE),
]


def redact_secrets(value: Any, extra_secrets: list[str] | None = None) -> Any:
    """Recursively redact API keys and bearer tokens from any string, list, or dict."""
    if isinstance(value, str):
        text = value
        for secret in extra_secrets or []:
            if secret and len(secret) >= 6:
                text = text.replace(secret, "[REDACTED]")
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub("[REDACTED]", text)
        return text
    if isinstance(value, list):
        return [redact_secrets(v, extra_secrets) for v in value]
    if isinstance(value, dict):
        return {k: redact_secrets(v, extra_secrets) for k, v in value.items()}
    return value


class EventLogger:
    """Structured JSONL logger with automatic API-key redaction."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        if log_path is None:
            DEFAULT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            self.log_path = DEFAULT_LOGS_DIR / f"run_{ts}.jsonl"
        else:
            self.log_path = Path(log_path)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self._secrets: list[str] = []
        for env_name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "API_KEY"):
            val = os.getenv(env_name)
            if val:
                self._secrets.append(val)

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        safe_record = redact_secrets(record, self._secrets)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(safe_record) + "\n")
