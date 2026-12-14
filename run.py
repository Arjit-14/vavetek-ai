"""Single-command CLI entry point for the Autonomous 3D Navigation AI Agent.

Usage:
  python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.agent import NavigationAgent
from src.llm_client import LLMClientError, create_llm_client_from_env
from src.session_io import (
    EventLogger,
    MalformedInputError,
    build_result,
    load_and_validate_scene,
    load_session,
    save_session,
    write_result,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous 3D Navigation AI Agent"
    )
    parser.add_argument("--scene", required=True, help="Path to scene JSON file.")
    parser.add_argument("--request", required=True, help="Natural-language navigation request.")
    parser.add_argument("--out", required=True, help="Output path for result JSON.")
    parser.add_argument(
        "--session",
        default=None,
        help="Optional session JSON file to persist constraints across calls.",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Optional path for the JSONL event log file (defaults to logs/run_<timestamp>.jsonl).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Also generate a 3D PNG plot and an interactive animated 3D HTML viewer next to --out.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    args = parse_args(argv)
    logger = EventLogger(args.log)

    existing_history: list[dict] = []
    scene_id_fallback = "unknown"

    try:
        # Load scene from existing session if present; otherwise load from --scene
        session_data = load_session(args.session) if args.session else None
        if session_data is not None:
            scene = session_data["scene"]
            existing_history = list(session_data.get("history", []))
            logger.log("session_loaded", session_path=args.session, scene_id=scene["id"])
        else:
            scene = load_and_validate_scene(args.scene)
        scene_id_fallback = scene["id"]

        llm_client = create_llm_client_from_env()
        agent = NavigationAgent(
            llm_client=llm_client,
            logger=logger,
            base_scene_path=args.scene,
        )
        result, updated_scene = agent.run(scene, args.request)

        write_result(args.out, result)

        if args.session and result["status"] != "error":
            save_session(
                args.session,
                updated_scene,
                history_entry={
                    "request": args.request,
                    "status": result["status"],
                    "recommended_route_id": result["recommended_route_id"],
                },
                existing_history=existing_history,
            )
            logger.log("session_saved", session_path=args.session, scene_id=updated_scene["id"])

        if args.visualize and result["status"] != "error":
            try:
                from visualize import render_interactive_html, render_plot

                out_stem = Path(args.out).with_suffix("")
                render_plot(updated_scene, result, f"{out_stem}.png")
                render_interactive_html(
                    updated_scene, result, f"{out_stem}.html", log_path=logger.log_path
                )
            except Exception as vis_exc:
                logger.log("visualize_warning", message=str(vis_exc))

        print(
            f"[{result['status'].upper()}] scene={result['scene_id']} "
            f"routes={len(result['routes'])} recommended={result['recommended_route_id']} "
            f"attempts={result['attempts']}/{result['max_attempts']} -> {args.out}"
        )
        return 0

    except MalformedInputError as exc:
        err_result = build_result(
            scene_id=scene_id_fallback,
            request=args.request,
            status="error",
            preference=None,
            constraints_applied=None,
            routes=[],
            recommended_route_id=None,
            attempts=0,
            explanation=f"Input validation failed: {exc}",
            error={"code": "MALFORMED_INPUT", "message": str(exc)},
        )
        logger.log("run_error", code="MALFORMED_INPUT", message=str(exc))
        write_result(args.out, err_result)
        print(f"[ERROR: MALFORMED_INPUT] {exc} -> {args.out}")
        return 0

    except LLMClientError as exc:
        err_result = build_result(
            scene_id=scene_id_fallback,
            request=args.request,
            status="error",
            preference=None,
            constraints_applied=None,
            routes=[],
            recommended_route_id=None,
            attempts=0,
            explanation=f"LLM client error: {exc}",
            error={"code": "LLM_FAILURE", "message": str(exc)},
        )
        logger.log("run_error", code="LLM_FAILURE", message=str(exc))
        write_result(args.out, err_result)
        print(f"[ERROR: LLM_FAILURE] {exc} -> {args.out}")
        return 0

    except Exception as exc:
        err_result = build_result(
            scene_id=scene_id_fallback,
            request=args.request,
            status="error",
            preference=None,
            constraints_applied=None,
            routes=[],
            recommended_route_id=None,
            attempts=0,
            explanation=f"Unexpected error: {exc}",
            error={"code": "OTHER", "message": str(exc)},
        )
        logger.log("run_error", code="OTHER", message=str(exc))
        write_result(args.out, err_result)
        print(f"[ERROR: OTHER] {exc} -> {args.out}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
