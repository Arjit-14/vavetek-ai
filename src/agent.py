"""Autonomous 3D Navigation AI Agent with LLM-driven tool selection and deterministic verification."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from src.geometry import validate_route
from src.llm_client import BaseLLMClient, LLMClientError
from src.planner import (
    check_feasibility,
    generate_candidate_routes,
    select_distinct_routes,
)
from src.session_io import (
    MAX_ATTEMPTS,
    EventLogger,
    MalformedInputError,
    apply_constraint_updates,
    build_constraints_applied,
    build_result,
)

MAX_TOOL_RETRIES: int = 3
MAX_AGENT_TURNS: int = 20

SYSTEM_PROMPT = """You are an Autonomous 3D Drone Navigation AI Agent.
Your job is to interpret the user's natural-language request, update any changed constraints while preserving unchanged ones, check feasibility, find up to 3 distinct valid 3D routes using deterministic tools, and recommend the rank-1 route.

CRITICAL RULES:
1. NEVER invent, guess, or calculate route coordinates, lengths, or clearances yourself. Always use the provided tools.
2. First, if the user's request changes ANY constraint (altitude cap, max distance, clearance, preference like 'shortest' or 'clearance', or obstacle set like 'Use case B obstacles'), call `update_constraints` first.
3. Next, call `check_feasibility` to verify whether start/goal are valid and whether a route can exist.
   - If `check_feasibility` returns `feasible: false` with `proven: true`, stop planning and call `finish_task` with a clear explanation quoting the proof.
4. Otherwise, call `plan_and_validate` with a strategy (`direct`, `corridor_bypass`, `astar_shortest`, or `astar_clearance`).
   - Each call counts as 1 planning attempt (max 12).
   - If you have fewer than 3 distinct valid routes (or want higher-clearance routes when preference is `clearance`), retry with another strategy (`corridor_bypass`, `astar_shortest`, or `astar_clearance`).
   - When preference is `clearance`, make sure to try `astar_clearance` as well as `corridor_bypass` to maximize clearance.
5. Once you have 3 distinct valid routes (or exhausted strategies / proved infeasibility), call `finish_task` with a concise explanation that quotes the exact computed `length_m` and `min_clearance_m` of the recommended route (and mentions any rejected routes if helpful).
"""

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "update_constraints",
            "description": (
                "Update one or more navigation constraints from the user's request while keeping "
                "all other constraints unchanged."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "obstacles_from_case": {
                        "type": "string",
                        "description": "Load obstacles from another case file, e.g. 'Case B' or 'case_b.json'.",
                    },
                    "max_altitude": {
                        "type": "number",
                        "description": "New maximum altitude cap in metres.",
                    },
                    "max_distance": {
                        "type": "number",
                        "description": "New maximum travel distance in metres.",
                    },
                    "clearance": {
                        "type": "number",
                        "description": "New minimum obstacle clearance in metres.",
                    },
                    "preference": {
                        "type": "string",
                        "enum": ["shortest", "clearance"],
                        "description": "User optimization preference: 'shortest' or 'clearance'.",
                    },
                    "remove_obstacle_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of obstacle IDs to remove.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feasibility",
            "description": (
                "Deterministically check if start/goal violate constraints, straight-line distance exceeds "
                "max_distance, or obstacles completely block the allowed cross-section between start and goal."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_and_validate",
            "description": (
                "Run one planning attempt using a deterministic route generator strategy and validate all "
                "generated candidates against bounds, altitude, distance, and segment-level obstacle clearance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy": {
                        "type": "string",
                        "enum": ["direct", "corridor_bypass", "astar_shortest", "astar_clearance"],
                        "description": (
                            "Planning strategy: 'direct' (straight line), 'corridor_bypass' (geometric detours "
                            "and gaps), 'astar_shortest' (3D A* shortest), or 'astar_clearance' (3D A* max clearance)."
                        ),
                    }
                },
                "required": ["strategy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": (
                "Finalize the task and provide a concise recommendation or infeasibility explanation "
                "quoting the exact computed metrics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "explanation": {
                        "type": "string",
                        "description": "Concise explanation quoting exact computed length_m and min_clearance_m (or infeasibility proof).",
                    }
                },
                "required": ["explanation"],
            },
        },
    },
]


class NavigationAgent:
    """Orchestrates LLM tool selection and deterministic 3D navigation tools."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        logger: EventLogger,
        base_scene_path: str | Path,
        tool_overrides: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.llm = llm_client
        self.logger = logger
        self.base_scene_path = Path(base_scene_path)
        self.tool_overrides = tool_overrides or {}

    def _call_with_retries(
        self,
        tool_name: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        last_exc: Exception | None = None
        for retry_idx in range(1, MAX_TOOL_RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except MalformedInputError:
                raise
            except Exception as exc:
                last_exc = exc
                self.logger.log(
                    "tool_retry",
                    tool=tool_name,
                    attempt=retry_idx,
                    max_retries=MAX_TOOL_RETRIES,
                    error=str(exc),
                )
        raise RuntimeError(
            f"Tool '{tool_name}' failed after {MAX_TOOL_RETRIES} retries: {last_exc}"
        ) from last_exc

    def run(
        self,
        initial_scene: dict[str, Any],
        request: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute one user request and return (result_dict, updated_scene_dict)."""
        scene = copy.deepcopy(initial_scene)
        attempts = 0
        valid_pool: list[dict[str, Any]] = []
        rejected_routes: list[dict[str, Any]] = []
        rejected_seen: set[str] = set()
        feasibility_info: dict[str, Any] | None = None
        finished = False
        final_explanation = ""

        self.logger.log(
            "run_start",
            scene_id=scene["id"],
            request=request,
            initial_constraints=build_constraints_applied(scene),
            preference=scene["preference"],
        )

        user_prompt = (
            f"Current scene state:\n{json.dumps(scene, indent=2)}\n\n"
            f"User request: {request}\n\n"
            "Use the tools to handle any constraint updates, check feasibility, plan and validate up to 3 "
            "distinct valid routes, and then call finish_task with a concise explanation quoting computed metrics."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            for turn in range(1, MAX_AGENT_TURNS + 1):
                response = self.llm.chat(messages, TOOLS_SCHEMA)
                self.logger.log(
                    "llm_turn",
                    turn=turn,
                    content=response.content,
                    tool_calls=[{"name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls],
                )

                # Record assistant message in conversation history
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": response.content or "",
                }
                if response.tool_calls:
                    tc_payloads = []
                    for tc in response.tool_calls:
                        tc_entry: dict[str, Any] = {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        if tc.extra_content is not None:
                            tc_entry["extra_content"] = tc.extra_content
                        tc_payloads.append(tc_entry)
                    assistant_msg["tool_calls"] = tc_payloads
                messages.append(assistant_msg)

                if not response.tool_calls:
                    if response.content.strip():
                        final_explanation = response.content.strip()
                    break

                for tc in response.tool_calls:
                    self.logger.log("tool_call", tool=tc.name, arguments=tc.arguments)

                    if tc.name == "update_constraints":
                        updater = self.tool_overrides.get(
                            "update_constraints", apply_constraint_updates
                        )
                        scene = self._call_with_retries(
                            "update_constraints",
                            updater,
                            scene,
                            tc.arguments,
                            self.base_scene_path,
                        )
                        # Constraints changed -> clear prior candidates & feasibility cache
                        valid_pool.clear()
                        rejected_routes.clear()
                        rejected_seen.clear()
                        feasibility_info = None
                        tool_output: dict[str, Any] = {
                            "status": "updated",
                            "scene_id": scene["id"],
                            "preference": scene["preference"],
                            "constraints_applied": build_constraints_applied(scene),
                        }

                    elif tc.name == "check_feasibility":
                        checker = self.tool_overrides.get("check_feasibility", check_feasibility)
                        feasibility_info = self._call_with_retries(
                            "check_feasibility", checker, scene
                        )
                        tool_output = feasibility_info

                    elif tc.name == "plan_and_validate":
                        if attempts >= MAX_ATTEMPTS:
                            tool_output = {
                                "error": f"Attempt limit ({MAX_ATTEMPTS}) reached. Call finish_task now.",
                                "attempts_used": attempts,
                            }
                        else:
                            attempts += 1
                            strategy = str(tc.arguments.get("strategy", "corridor_bypass"))
                            generator = self.tool_overrides.get(
                                "generate_candidate_routes", generate_candidate_routes
                            )
                            existing_top = select_distinct_routes(
                                valid_pool, preference=scene["preference"], max_routes=3
                            )
                            candidates = self._call_with_retries(
                                "plan_and_validate",
                                generator,
                                scene,
                                strategy,
                                [r["waypoints"] for r in existing_top],
                            )

                            validator = self.tool_overrides.get("validate_route", validate_route)
                            batch_valid = 0
                            batch_rejected = 0

                            for wp in candidates:
                                val = self._call_with_retries(
                                    "validate_route", validator, wp, scene
                                )
                                self.logger.log(
                                    "validation_outcome",
                                    attempt=attempts,
                                    strategy=strategy,
                                    valid=val["valid"],
                                    length_m=val["length_m"],
                                    min_clearance_m=val["min_clearance_m"],
                                    failed_checks=val["failed_checks"],
                                )
                                if val["valid"]:
                                    batch_valid += 1
                                    valid_pool.append(
                                        {
                                            "waypoints": wp,
                                            "length_m": val["length_m"],
                                            "min_clearance_m": val["min_clearance_m"],
                                            "validation": {
                                                "status": "valid",
                                                "checks": val["checks"],
                                            },
                                        }
                                    )
                                else:
                                    batch_rejected += 1
                                    if val["failed_checks"] and len(wp) >= 2:
                                        key = json.dumps(wp)
                                        if key not in rejected_seen and len(rejected_routes) < 10:
                                            rejected_seen.add(key)
                                            rejected_routes.append(
                                                {
                                                    "id": f"X{len(rejected_routes) + 1}",
                                                    "waypoints": wp,
                                                    "failed_checks": val["failed_checks"],
                                                }
                                            )

                            distinct_now = select_distinct_routes(
                                valid_pool, preference=scene["preference"], max_routes=3
                            )
                            tool_output = {
                                "attempt": attempts,
                                "max_attempts": MAX_ATTEMPTS,
                                "strategy": strategy,
                                "candidates_evaluated": len(candidates),
                                "batch_valid": batch_valid,
                                "batch_rejected": batch_rejected,
                                "distinct_valid_routes_count": len(distinct_now),
                                "top_routes_summary": [
                                    {
                                        "id": r["id"],
                                        "rank": r["rank"],
                                        "length_m": r["length_m"],
                                        "min_clearance_m": r["min_clearance_m"],
                                        "num_waypoints": len(r["waypoints"]),
                                    }
                                    for r in distinct_now
                                ],
                            }

                    elif tc.name == "finish_task":
                        final_explanation = str(tc.arguments.get("explanation", "")).strip()
                        finished = True
                        tool_output = {"status": "finalizing"}

                    else:
                        tool_output = {"error": f"Unknown tool '{tc.name}'."}

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_output),
                        }
                    )

                    if finished:
                        break

                if finished:
                    break

        except MalformedInputError as exc:
            err_res = build_result(
                scene_id=scene.get("id", "unknown"),
                request=request,
                status="error",
                preference=None,
                constraints_applied=None,
                routes=[],
                recommended_route_id=None,
                attempts=attempts,
                explanation=f"Malformed input encountered: {exc}",
                error={"code": "MALFORMED_INPUT", "message": str(exc)},
            )
            self.logger.log("run_error", code="MALFORMED_INPUT", message=str(exc))
            return err_res, scene

        except LLMClientError as exc:
            err_res = build_result(
                scene_id=scene.get("id", "unknown"),
                request=request,
                status="error",
                preference=None,
                constraints_applied=None,
                routes=[],
                recommended_route_id=None,
                attempts=attempts,
                explanation=f"LLM failure after bounded retries: {exc}",
                error={"code": "LLM_FAILURE", "message": str(exc)},
            )
            self.logger.log("run_error", code="LLM_FAILURE", message=str(exc))
            return err_res, scene

        except Exception as exc:
            err_res = build_result(
                scene_id=scene.get("id", "unknown"),
                request=request,
                status="error",
                preference=None,
                constraints_applied=None,
                routes=[],
                recommended_route_id=None,
                attempts=attempts,
                explanation=f"Tool execution failed after bounded retries: {exc}",
                error={"code": "TOOL_FAILURE", "message": str(exc)},
            )
            self.logger.log("run_error", code="TOOL_FAILURE", message=str(exc))
            return err_res, scene

        # Assemble honest, schema-compliant final result
        preference = scene["preference"]
        top_routes = select_distinct_routes(valid_pool, preference=preference, max_routes=3)
        constraints_applied = build_constraints_applied(scene)

        shortfall: dict[str, Any] | None = None
        if len(top_routes) == 3:
            status = "ok"
            recommended_id: str | None = top_routes[0]["id"]
        elif 1 <= len(top_routes) <= 2:
            status = "partial"
            recommended_id = top_routes[0]["id"]
            shortfall = {
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": (
                    f"Found {len(top_routes)} distinct valid route(s) within {attempts} attempt(s), "
                    "and could not find 3 pairwise-distinct (>= 1.5 m) valid routes."
                ),
            }
        else:
            recommended_id = None
            if feasibility_info and not feasibility_info.get("feasible") and feasibility_info.get("proven"):
                status = "infeasible"
                shortfall = {
                    "kind": "proven",
                    "code": feasibility_info.get("code") or "OTHER",
                    "reason": str(feasibility_info.get("reason")),
                }
            else:
                status = "not_found"
                shortfall = {
                    "kind": "budget_exhausted",
                    "code": "SEARCH_BUDGET_EXHAUSTED",
                    "reason": (
                        f"No valid route was found after {attempts} planning attempt(s) "
                        "and infeasibility could not be geometrically proven."
                    ),
                }

        if not final_explanation:
            if top_routes:
                best = top_routes[0]
                final_explanation = (
                    f"{best['id']} is recommended for preference '{preference}': "
                    f"length {best['length_m']} m and minimum clearance {best['min_clearance_m']} m "
                    f"(from {len(top_routes)} distinct valid route(s))."
                )
            elif shortfall:
                final_explanation = shortfall["reason"]
            else:
                final_explanation = "No valid route found."

        result = build_result(
            scene_id=scene["id"],
            request=request,
            status=status,
            preference=preference,
            constraints_applied=constraints_applied,
            routes=top_routes,
            recommended_route_id=recommended_id,
            attempts=attempts,
            explanation=final_explanation,
            rejected_routes=rejected_routes if rejected_routes else None,
            shortfall=shortfall,
        )

        self.logger.log(
            "decision_summary",
            scene_id=scene["id"],
            status=status,
            preference=preference,
            attempts=attempts,
            routes_found=len(top_routes),
            recommended_route_id=recommended_id,
            explanation=final_explanation,
        )
        return result, scene
