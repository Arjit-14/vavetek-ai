"""Offline test suite for the Autonomous 3D Navigation AI Agent.

Runs completely offline using a deterministic StubLLM (no internet or API keys required).
Covers all required scenarios:
  1. Successful run (3 distinct valid routes + schema validation)
  2. Invalid route detection, rejection logging, and retry
  3. Infeasible scene (proven wall separation -> status='infeasible')
  4. Malformed input (CLI writes schema-valid error JSON and exits 0)
  5. Simulated tool failure (transient retry recovery + permanent failure after 3 retries)
  6. Session constraint persistence, ranking tie-breakers, and API-key redaction
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import run as cli
from src.agent import NavigationAgent
from src.geometry import are_routes_distinct, validate_route
from src.llm_client import BaseLLMClient, LLMResponse, ToolCall
from src.planner import rank_routes
from src.session_io import (
    EventLogger,
    apply_constraint_updates,
    load_and_validate_scene,
    load_session,
    save_session,
    validate_result_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
EXAMPLES_DIR = PROJECT_ROOT / "examples"


class StubLLM(BaseLLMClient):
    """Deterministic scripted LLM stub for offline testing."""

    def __init__(self, scripted_turns: list[LLMResponse]) -> None:
        self._turns = list(scripted_turns)
        self._idx = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        if self._idx < len(self._turns):
            resp = self._turns[self._idx]
            self._idx += 1
            return resp
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="call_fallback_finish",
                    name="finish_task",
                    arguments={"explanation": "Completed offline stub run."},
                )
            ],
        )


def test_geometry_matches_sample_case_a() -> None:
    """Verify exact length, clearance, distinctness, and rejection against sample_result_case_a.json."""
    scene = load_and_validate_scene(DATASETS_DIR / "case_a.json")
    sample = json.loads((EXAMPLES_DIR / "sample_result_case_a.json").read_text(encoding="utf-8"))

    for route in sample["routes"]:
        res = validate_route(route["waypoints"], scene)
        assert res["valid"] is True
        assert abs(res["length_m"] - route["length_m"]) <= 0.001
        assert abs(res["min_clearance_m"] - route["min_clearance_m"]) <= 0.001

    for rej in sample["rejected_routes"]:
        res = validate_route(rej["waypoints"], scene)
        assert res["valid"] is False
        assert res["failed_checks"] == rej["failed_checks"]

    routes = sample["routes"]
    assert are_routes_distinct(routes[0]["waypoints"], routes[1]["waypoints"])
    assert are_routes_distinct(routes[0]["waypoints"], routes[2]["waypoints"])
    assert are_routes_distinct(routes[1]["waypoints"], routes[2]["waypoints"])


def test_successful_run_and_invalid_route_retry(tmp_path: Path) -> None:
    """Covers both (1) invalid route rejection + retry and (2) successful 3-route run."""
    scene = load_and_validate_scene(DATASETS_DIR / "case_a.json")
    log_path = tmp_path / "run.jsonl"
    logger = EventLogger(log_path)

    stub = StubLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="check_feasibility", arguments={})]),
            # Attempt 1: direct line through O1 -> must be rejected!
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c2", name="plan_and_validate", arguments={"strategy": "direct"})
                ]
            ),
            # Attempt 2: retry with corridor_bypass -> finds 3 distinct valid routes!
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="plan_and_validate",
                        arguments={"strategy": "corridor_bypass"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c4",
                        name="finish_task",
                        arguments={
                            "explanation": "Recommended R1 as shortest valid route after rejecting the blocked direct route."
                        },
                    )
                ]
            ),
        ]
    )

    agent = NavigationAgent(stub, logger, DATASETS_DIR / "case_a.json")
    result, _ = agent.run(scene, "Find three routes and recommend the shortest.")

    assert validate_result_schema(result) == []
    assert result["status"] == "ok"
    assert len(result["routes"]) == 3
    assert result["recommended_route_id"] == "R1"
    assert result["attempts"] == 2
    assert "rejected_routes" in result
    assert any("obstacle_clearance" in r["failed_checks"] for r in result["rejected_routes"])

    # Every returned route must be valid and pairwise distinct
    for r in result["routes"]:
        assert validate_route(r["waypoints"], scene)["valid"] is True
    for i in range(3):
        for j in range(i + 1, 3):
            assert are_routes_distinct(result["routes"][i]["waypoints"], result["routes"][j]["waypoints"])

    assert log_path.exists()
    events = [json.loads(line)["event"] for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert "tool_call" in events
    assert "validation_outcome" in events
    assert "decision_summary" in events


def test_infeasible_scene_case_c(tmp_path: Path) -> None:
    """Case C solid wall must be proven infeasible with status='infeasible' and 0 routes."""
    scene = load_and_validate_scene(DATASETS_DIR / "case_c.json")
    logger = EventLogger(tmp_path / "case_c.jsonl")

    stub = StubLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="check_feasibility", arguments={})]),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="finish_task",
                        arguments={"explanation": "No valid route exists: wall separates start and goal."},
                    )
                ]
            ),
        ]
    )

    agent = NavigationAgent(stub, logger, DATASETS_DIR / "case_c.json")
    result, _ = agent.run(scene, "Find three routes and recommend the shortest.")

    assert validate_result_schema(result) == []
    assert result["status"] == "infeasible"
    assert result["routes"] == []
    assert result["recommended_route_id"] is None
    assert result["shortfall"]["kind"] == "proven"
    assert result["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"


def test_malformed_input_cli_exits_zero(tmp_path: Path) -> None:
    """Malformed scene JSON must write a schema-valid error result and exit with code 0."""
    bad_scene = tmp_path / "bad_scene.json"
    bad_scene.write_text("{not valid json", encoding="utf-8")
    out_path = tmp_path / "err_result.json"
    log_path = tmp_path / "err.jsonl"

    exit_code = cli.main(
        [
            "--scene",
            str(bad_scene),
            "--request",
            "Find three routes.",
            "--out",
            str(out_path),
            "--log",
            str(log_path),
        ]
    )

    assert exit_code == 0
    assert out_path.exists()
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert validate_result_schema(result) == []
    assert result["status"] == "error"
    assert result["error"]["code"] == "MALFORMED_INPUT"
    assert result["routes"] == []
    assert result["recommended_route_id"] is None


def test_simulated_tool_failure_transient_recovery(tmp_path: Path) -> None:
    """A tool that fails twice and succeeds on retry #3 must recover cleanly and log retries."""
    scene = load_and_validate_scene(DATASETS_DIR / "case_a.json")
    log_path = tmp_path / "transient.jsonl"
    logger = EventLogger(log_path)

    from src.planner import generate_candidate_routes

    call_count = {"n": 0}

    def flaky_generator(sc: dict[str, Any], strategy: str, existing: Any = None) -> Any:
        call_count["n"] += 1
        if call_count["n"] <= 2:
            raise RuntimeError("Simulated transient planner failure")
        return generate_candidate_routes(sc, strategy=strategy, existing_routes=existing)

    stub = StubLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="check_feasibility", arguments={})]),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c2", name="plan_and_validate", arguments={"strategy": "corridor_bypass"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c3", name="finish_task", arguments={"explanation": "Recovered after retries."})
                ]
            ),
        ]
    )

    agent = NavigationAgent(
        stub,
        logger,
        DATASETS_DIR / "case_a.json",
        tool_overrides={"generate_candidate_routes": flaky_generator},
    )
    result, _ = agent.run(scene, "Find three routes.")

    assert validate_result_schema(result) == []
    assert result["status"] == "ok"
    assert call_count["n"] == 3
    events = [json.loads(line)["event"] for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert events.count("tool_retry") == 2


def test_simulated_tool_failure_permanent_error(tmp_path: Path) -> None:
    """A tool that always fails must stop after 3 bounded retries and return status='error'."""
    scene = load_and_validate_scene(DATASETS_DIR / "case_a.json")
    log_path = tmp_path / "perm_fail.jsonl"
    logger = EventLogger(log_path)

    call_count = {"n": 0}

    def broken_generator(*args: Any, **kwargs: Any) -> Any:
        call_count["n"] += 1
        raise RuntimeError("Simulated permanent tool crash")

    stub = StubLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="plan_and_validate", arguments={"strategy": "corridor_bypass"})
                ]
            )
        ]
    )

    agent = NavigationAgent(
        stub,
        logger,
        DATASETS_DIR / "case_a.json",
        tool_overrides={"generate_candidate_routes": broken_generator},
    )
    result, _ = agent.run(scene, "Find three routes.")

    assert validate_result_schema(result) == []
    assert result["status"] == "error"
    assert result["error"]["code"] == "TOOL_FAILURE"
    assert call_count["n"] == 3
    events = [json.loads(line)["event"] for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert events.count("tool_retry") == 3


def test_session_persistence_and_constraint_updates(tmp_path: Path) -> None:
    """Session keeps unchanged constraints while applying Case B obstacles and altitude=4m."""
    scene_a = load_and_validate_scene(DATASETS_DIR / "case_a.json")
    sess_file = tmp_path / "session.json"
    save_session(sess_file, scene_a, {"request": "case A"})

    loaded = load_session(sess_file)
    assert loaded is not None
    updated = apply_constraint_updates(
        loaded["scene"],
        {"obstacles_from_case": "Case B", "max_altitude": 4},
        DATASETS_DIR / "case_a.json",
    )

    assert [o["id"] for o in updated["obstacles"]] == ["O1", "O2"]
    assert updated["max_altitude"] == 4.0
    assert updated["max_distance"] == 30.0
    assert updated["clearance"] == 0.5
    assert updated["preference"] == "shortest"


def test_ranking_tie_breakers() -> None:
    """Primary values within 0.001 m tie-break on secondary metric, then waypoint count."""
    r_a = {"waypoints": [[0, 0, 0], [5, 0, 0], [10, 0, 0]], "length_m": 10.000, "min_clearance_m": 0.6}
    r_b = {"waypoints": [[0, 0, 0], [10, 0, 0]], "length_m": 10.0005, "min_clearance_m": 0.9}
    ranked = rank_routes([r_a, r_b], preference="shortest")
    assert ranked[0]["min_clearance_m"] == 0.9
    assert ranked[0]["id"] == "R1"
    assert ranked[1]["id"] == "R2"


def test_logger_redacts_api_keys(tmp_path: Path) -> None:
    """API keys and bearer tokens must never appear in JSONL logs."""
    log_path = tmp_path / "sec.jsonl"
    logger = EventLogger(log_path)
    logger.log("error", detail="Failed with key sk-testsecret1234567890 and AQ.AbCdEfGhIjKlMnOpQrStUv")
    text = log_path.read_text(encoding="utf-8")
    assert "sk-testsecret" not in text
    assert "AQ.AbCdEf" not in text
    assert "[REDACTED]" in text
