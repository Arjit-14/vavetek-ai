"""3D static PNG and interactive animated HTML route visualizer.

Usage:
  # Render both PNG and interactive 3D HTML for all 4 public cases -> results/plots/
  python visualize.py --all

  # Render for any scene + result (+ optional JSONL log)
  python visualize.py --scene datasets/case_a.json --result results/result_A.json --out results/plots/case_a.png --html results/plots/case_a.html --log logs/run_case_a.jsonl
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _box_faces(bmin: list[float], bmax: list[float]) -> list[list[tuple[float, float, float]]]:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    v = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    return [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[4], v[7], v[3], v[0]],
    ]


def _sample_animation_frames(waypoints: list[list[float]], num_frames: int = 60) -> list[list[float]]:
    """Sample evenly spaced 3D points along a polyline for smooth drone animation."""
    if len(waypoints) < 2:
        return waypoints
    seg_lens = [
        math.dist(waypoints[i], waypoints[i + 1]) for i in range(len(waypoints) - 1)
    ]
    total = sum(seg_lens)
    if total <= 1e-9:
        return [waypoints[0]]

    frames: list[list[float]] = []
    for k in range(num_frames + 1):
        target = total * (k / num_frames)
        acc = 0.0
        for i, sl in enumerate(seg_lens):
            if acc + sl >= target or i == len(seg_lens) - 1:
                t = 0.0 if sl <= 1e-9 else min(1.0, max(0.0, (target - acc) / sl))
                a, b = waypoints[i], waypoints[i + 1]
                frames.append(
                    [
                        round(a[0] + t * (b[0] - a[0]), 4),
                        round(a[1] + t * (b[1] - a[1]), 4),
                        round(a[2] + t * (b[2] - a[2]), 4),
                    ]
                )
                break
            acc += sl
    return frames


def render_plot(
    scene_data_or_path: dict[str, Any] | str | Path,
    result_data_or_path: dict[str, Any] | str | Path,
    out_path: str | Path,
    title: str | None = None,
) -> None:
    """Render a static 3D PNG plot of the scene, obstacles, altitude cap, and routes."""
    scene: dict[str, Any] = (
        scene_data_or_path
        if isinstance(scene_data_or_path, dict)
        else json.loads(Path(scene_data_or_path).read_text(encoding="utf-8"))
    )
    result: dict[str, Any] = (
        result_data_or_path
        if isinstance(result_data_or_path, dict)
        else json.loads(Path(result_data_or_path).read_text(encoding="utf-8"))
    )

    bmin = scene["bounds"]["min"]
    bmax = scene["bounds"]["max"]
    applied = result.get("constraints_applied") or {}
    start = applied.get("start", scene["start"])
    goal = applied.get("goal", scene["goal"])
    max_alt = applied.get("max_altitude", scene["max_altitude"])

    fig = plt.figure(figsize=(8.5, 6.8), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    for obs in scene.get("obstacles", []):
        faces = _box_faces(obs["min"], obs["max"])
        poly = Poly3DCollection(
            faces,
            facecolors="#d9534f",
            edgecolors="#7a1c1a",
            linewidths=1.0,
            alpha=0.35,
        )
        ax.add_collection3d(poly)
        cx = 0.5 * (obs["min"][0] + obs["max"][0])
        cy = 0.5 * (obs["min"][1] + obs["max"][1])
        cz = 0.5 * (obs["min"][2] + obs["max"][2])
        ax.text(cx, cy, cz, obs["id"], color="#7a1c1a", fontsize=10, fontweight="bold", ha="center")

    if max_alt < bmax[2] - 1e-6:
        plane = [
            [
                (bmin[0], bmin[1], max_alt),
                (bmax[0], bmin[1], max_alt),
                (bmax[0], bmax[1], max_alt),
                (bmin[0], bmax[1], max_alt),
            ]
        ]
        cap = Poly3DCollection(
            plane,
            facecolors="#5bc0de",
            edgecolors="#31708f",
            linestyles="--",
            linewidths=0.9,
            alpha=0.12,
        )
        ax.add_collection3d(cap)
        ax.text(
            bmin[0] + 0.4,
            bmax[1] - 0.5,
            max_alt + 0.25,
            f"max_altitude = {max_alt} m",
            color="#31708f",
            fontsize=8.5,
        )

    ax.scatter([start[0]], [start[1]], [start[2]], color="#1f77b4", s=65, marker="o", zorder=10)
    ax.text(start[0], start[1], start[2] + 0.45, "start", color="#1f77b4", fontsize=9.5, fontweight="bold")
    ax.scatter([goal[0]], [goal[1]], [goal[2]], color="#2ca02c", s=65, marker="s", zorder=10)
    ax.text(goal[0], goal[1], goal[2] + 0.45, "goal", color="#2ca02c", fontsize=9.5, fontweight="bold")

    for idx, rej in enumerate(result.get("rejected_routes", [])[:2]):
        wps = rej["waypoints"]
        xs = [p[0] for p in wps]
        ys = [p[1] for p in wps]
        zs = [p[2] for p in wps]
        label = f"{rej.get('id', 'X')} (rejected: {', '.join(rej['failed_checks'])})" if idx == 0 else None
        ax.plot(xs, ys, zs, color="#c9302c", linestyle="--", linewidth=1.2, alpha=0.7, label=label)

    palette = ["#2ca02c", "#ff7f0e", "#9467bd"]
    for idx, route in enumerate(result.get("routes", [])):
        wps = route["waypoints"]
        xs = [p[0] for p in wps]
        ys = [p[1] for p in wps]
        zs = [p[2] for p in wps]
        is_best = route["id"] == result.get("recommended_route_id")
        star = " ★" if is_best else ""
        label = (
            f"{route['id']}{star}: len={route['length_m']:.3f} m, "
            f"clr={route['min_clearance_m']:.3f} m"
        )
        ax.plot(
            xs,
            ys,
            zs,
            color=palette[idx % len(palette)],
            linewidth=3.0 if is_best else 2.0,
            marker="o",
            markersize=3.5,
            label=label,
        )

    ax.set_xlim(bmin[0], bmax[0])
    ax.set_ylim(bmin[1], bmax[1])
    ax.set_zlim(bmin[2], bmax[2])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=22, azim=-62)

    status = result.get("status", "unknown").upper()
    pref = result.get("preference") or "-"
    plot_title = title or f"Scene {result.get('scene_id', '?')} — {status} (preference: {pref})"
    ax.set_title(plot_title, fontsize=11.5, fontweight="bold", pad=12)

    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    elif status == "INFEASIBLE":
        ax.text2D(
            0.05,
            0.90,
            "INFEASIBLE: Wall blocks entire cross-section",
            transform=ax.transAxes,
            color="#a94442",
            fontsize=9.5,
            fontweight="bold",
            bbox={"facecolor": "#f2dede", "edgecolor": "#a94442", "pad": 4},
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved 3D PNG -> {out}")


def _summarize_log_events(log_path: str | Path | None) -> list[dict[str, str]]:
    if not log_path:
        return []
    path = Path(log_path)
    if not path.exists():
        return []

    summary: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("event", "")
        if kind == "tool_call":
            summary.append(
                {
                    "tag": "TOOL",
                    "color": "#38bdf8",
                    "text": f"Called {ev.get('tool')}({json.dumps(ev.get('arguments', {}))})",
                }
            )
        elif kind == "tool_retry":
            summary.append(
                {
                    "tag": "RETRY",
                    "color": "#f59e0b",
                    "text": f"Retried {ev.get('tool')} (attempt {ev.get('attempt')}/{ev.get('max_retries')})",
                }
            )
        elif kind == "validation_outcome":
            if ev.get("valid"):
                summary.append(
                    {
                        "tag": "VALID",
                        "color": "#22c55e",
                        "text": f"Attempt {ev.get('attempt')} ({ev.get('strategy')}): valid route len={ev.get('length_m')}m, clr={ev.get('min_clearance_m')}m",
                    }
                )
            else:
                summary.append(
                    {
                        "tag": "REJECT",
                        "color": "#ef4444",
                        "text": f"Attempt {ev.get('attempt')} ({ev.get('strategy')}): rejected {ev.get('failed_checks')}",
                    }
                )
        elif kind == "decision_summary":
            summary.append(
                {
                    "tag": "FINAL",
                    "color": "#a855f7",
                    "text": f"Status={str(ev.get('status', '')).upper()}, recommended={ev.get('recommended_route_id')}, attempts={ev.get('attempts')}/12",
                }
            )
    return summary[:30]


def render_interactive_html(
    scene_data_or_path: dict[str, Any] | str | Path,
    result_data_or_path: dict[str, Any] | str | Path,
    out_html_path: str | Path,
    log_path: str | Path | None = None,
    title: str | None = None,
) -> None:
    """Render an interactive 3D HTML viewer with orbit/zoom, drone flight animation, and log timeline."""
    scene: dict[str, Any] = (
        scene_data_or_path
        if isinstance(scene_data_or_path, dict)
        else json.loads(Path(scene_data_or_path).read_text(encoding="utf-8"))
    )
    result: dict[str, Any] = (
        result_data_or_path
        if isinstance(result_data_or_path, dict)
        else json.loads(Path(result_data_or_path).read_text(encoding="utf-8"))
    )

    bmin = scene["bounds"]["min"]
    bmax = scene["bounds"]["max"]
    applied = result.get("constraints_applied") or {}
    start = applied.get("start", scene["start"])
    goal = applied.get("goal", scene["goal"])
    max_alt = applied.get("max_altitude", scene["max_altitude"])
    status = result.get("status", "unknown").upper()
    pref = result.get("preference") or "-"
    page_title = title or f"Scene {result.get('scene_id', '?')} — {status} ({pref})"

    traces: list[dict[str, Any]] = []

    # Obstacles as 3D meshes
    for obs in scene.get("obstacles", []):
        x0, y0, z0 = obs["min"]
        x1, y1, z1 = obs["max"]
        traces.append(
            {
                "type": "mesh3d",
                "name": f"Obstacle {obs['id']}",
                "x": [x0, x1, x1, x0, x0, x1, x1, x0],
                "y": [y0, y0, y1, y1, y0, y0, y1, y1],
                "z": [z0, z0, z0, z0, z1, z1, z1, z1],
                "i": [0, 0, 4, 4, 0, 0, 2, 2, 1, 1, 0, 0],
                "j": [1, 2, 5, 6, 1, 5, 3, 7, 2, 6, 3, 7],
                "k": [2, 3, 6, 7, 5, 4, 7, 6, 6, 5, 7, 4],
                "color": "#ef4444",
                "opacity": 0.40,
                "flatshading": True,
                "hoverinfo": "name",
            }
        )

    # Altitude cap plane
    if max_alt < bmax[2] - 1e-6:
        traces.append(
            {
                "type": "mesh3d",
                "name": f"Altitude Cap ({max_alt} m)",
                "x": [bmin[0], bmax[0], bmax[0], bmin[0]],
                "y": [bmin[1], bmin[1], bmax[1], bmax[1]],
                "z": [max_alt, max_alt, max_alt, max_alt],
                "i": [0, 0],
                "j": [1, 2],
                "k": [2, 3],
                "color": "#38bdf8",
                "opacity": 0.16,
                "hoverinfo": "name",
            }
        )

    # Start and Goal
    traces.append(
        {
            "type": "scatter3d",
            "mode": "markers+text",
            "name": "Start",
            "x": [start[0]],
            "y": [start[1]],
            "z": [start[2]],
            "text": ["START"],
            "textposition": "top center",
            "marker": {"size": 7, "color": "#3b82f6"},
        }
    )
    traces.append(
        {
            "type": "scatter3d",
            "mode": "markers+text",
            "name": "Goal",
            "x": [goal[0]],
            "y": [goal[1]],
            "z": [goal[2]],
            "text": ["GOAL"],
            "textposition": "top center",
            "marker": {"size": 7, "color": "#22c55e", "symbol": "square"},
        }
    )

    # Rejected routes
    for rej in result.get("rejected_routes", [])[:3]:
        wps = rej["waypoints"]
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": f"{rej.get('id', 'X')} (rejected: {', '.join(rej['failed_checks'])})",
                "x": [p[0] for p in wps],
                "y": [p[1] for p in wps],
                "z": [p[2] for p in wps],
                "line": {"color": "#f87171", "width": 3, "dash": "dash"},
            }
        )

    # Valid routes
    palette = ["#22c55e", "#f59e0b", "#a855f7"]
    recommended_wps: list[list[float]] = []
    for idx, route in enumerate(result.get("routes", [])):
        wps = route["waypoints"]
        is_best = route["id"] == result.get("recommended_route_id")
        if is_best:
            recommended_wps = wps
        star = " ★" if is_best else ""
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines+markers",
                "name": f"{route['id']}{star} (len={route['length_m']:.3f}m, clr={route['min_clearance_m']:.3f}m)",
                "x": [p[0] for p in wps],
                "y": [p[1] for p in wps],
                "z": [p[2] for p in wps],
                "line": {"color": palette[idx % len(palette)], "width": 7 if is_best else 4},
                "marker": {"size": 4},
            }
        )

    # Animated drone marker trace (always last trace so JS can update it smoothly)
    anim_frames = _sample_animation_frames(recommended_wps, num_frames=70) if recommended_wps else []
    drone_trace_index = len(traces)
    if anim_frames:
        traces.append(
            {
                "type": "scatter3d",
                "mode": "markers",
                "name": "Drone (Animated)",
                "x": [anim_frames[0][0]],
                "y": [anim_frames[0][1]],
                "z": [anim_frames[0][2]],
                "marker": {"size": 9, "color": "#facc15", "symbol": "diamond"},
            }
        )

    log_items = _summarize_log_events(log_path)
    log_html = ""
    for item in log_items:
        log_html += (
            f'<div class="log-row"><span class="badge" style="background:{item["color"]}">'
            f'{html_lib.escape(item["tag"])}</span> '
            f'<span>{html_lib.escape(item["text"])}</span></div>\n'
        )
    if not log_html:
        log_html = '<div class="log-row">No log file attached for this view.</div>'

    explanation_safe = html_lib.escape(result.get("explanation", ""))
    request_safe = html_lib.escape(result.get("request", ""))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html_lib.escape(page_title)}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f172a; color: #e2e8f0; }}
    .wrap {{ display: grid; grid-template-columns: 1fr 340px; height: 100vh; }}
    .main {{ display: flex; flex-direction: column; padding: 14px; gap: 10px; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
    .title {{ font-size: 18px; font-weight: 700; }}
    .controls {{ display: flex; gap: 8px; }}
    button {{ background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #1d4ed8; }}
    button.sec {{ background: #334155; }}
    #plot {{ flex: 1; background: #1e293b; border-radius: 10px; }}
    .side {{ background: #111827; border-left: 1px solid #1f2937; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }}
    .card {{ background: #1e293b; border-radius: 8px; padding: 10px 12px; font-size: 13px; line-height: 1.45; }}
    .card h3 {{ margin: 0 0 6px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8; }}
    .log-row {{ margin-bottom: 6px; font-size: 12px; word-break: break-word; }}
    .badge {{ display: inline-block; padding: 1px 6px; border-radius: 4px; color: #0f172a; font-weight: 700; font-size: 10px; margin-right: 4px; }}
    @media (max-width: 900px) {{ .wrap {{ grid-template-columns: 1fr; height: auto; }} #plot {{ height: 65vh; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="main">
      <div class="header">
        <div class="title">{html_lib.escape(page_title)}</div>
        <div class="controls">
          <button id="playBtn" onclick="togglePlay()">&#9654; Play Drone</button>
          <button class="sec" onclick="resetDrone()">&#8634; Reset</button>
        </div>
      </div>
      <div id="plot"></div>
    </div>
    <div class="side">
      <div class="card">
        <h3>Request</h3>
        <div>{request_safe}</div>
      </div>
      <div class="card">
        <h3>Agent Explanation</h3>
        <div>{explanation_safe}</div>
      </div>
      <div class="card">
        <h3>Agent Decision &amp; Tool Log</h3>
        {log_html}
      </div>
    </div>
  </div>
  <script>
    const traces = {json.dumps(traces)};
    const animFrames = {json.dumps(anim_frames)};
    const droneTraceIndex = {drone_trace_index};
    const layout = {{
      paper_bgcolor: '#1e293b',
      plot_bgcolor: '#1e293b',
      font: {{ color: '#e2e8f0' }},
      margin: {{ l: 0, r: 0, t: 10, b: 0 }},
      legend: {{ x: 0.01, y: 0.99, bgcolor: 'rgba(15,23,42,0.75)' }},
      scene: {{
        xaxis: {{ title: 'X (m)', range: [{bmin[0]}, {bmax[0]}], gridcolor: '#334155' }},
        yaxis: {{ title: 'Y (m)', range: [{bmin[1]}, {bmax[1]}], gridcolor: '#334155' }},
        zaxis: {{ title: 'Z (m)', range: [{bmin[2]}, {bmax[2]}], gridcolor: '#334155' }},
        aspectmode: 'cube'
      }}
    }};
    Plotly.newPlot('plot', traces, layout, {{ responsive: true }});

    let frameIdx = 0;
    let timer = null;
    const playBtn = document.getElementById('playBtn');
    if (!animFrames.length) {{
      playBtn.disabled = true;
      playBtn.style.opacity = 0.45;
    }}

    function stepDrone() {{
      if (!animFrames.length) return;
      frameIdx = (frameIdx + 1) % animFrames.length;
      const p = animFrames[frameIdx];
      Plotly.restyle('plot', {{ x: [[p[0]]], y: [[p[1]]], z: [[p[2]]] }}, [droneTraceIndex]);
    }}

    function togglePlay() {{
      if (!animFrames.length) return;
      if (timer) {{
        clearInterval(timer);
        timer = null;
        playBtn.innerHTML = '&#9654; Play Drone';
      }} else {{
        timer = setInterval(stepDrone, 60);
        playBtn.innerHTML = '&#9208; Pause';
      }}
    }}

    function resetDrone() {{
      if (timer) togglePlay();
      if (!animFrames.length) return;
      frameIdx = 0;
      const p = animFrames[0];
      Plotly.restyle('plot', {{ x: [[p[0]]], y: [[p[1]]], z: [[p[2]]] }}, [droneTraceIndex]);
    }}
  </script>
</body>
</html>
"""
    out = Path(out_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"Saved interactive 3D HTML -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D navigation route PNGs and interactive HTML.")
    parser.add_argument("--all", action="store_true", help="Render all 4 public PNG + interactive HTML views.")
    parser.add_argument("--scene", help="Path to scene JSON.")
    parser.add_argument("--result", help="Path to result JSON.")
    parser.add_argument("--out", help="Output PNG path.")
    parser.add_argument("--html", help="Optional output interactive HTML path.")
    parser.add_argument("--log", help="Optional JSONL log path to display in HTML timeline.")
    args = parser.parse_args()

    if args.all:
        jobs = [
            ("datasets/case_a.json", "results/result_A.json", "logs/run_case_a.jsonl", "results/plots/case_a.png", "results/plots/case_a.html", "Case A — Shortest (O1, alt <= 9 m)"),
            ("datasets/case_b.json", "results/result_B.json", "logs/run_case_b.jsonl", "results/plots/case_b.png", "results/plots/case_b.html", "Case B — Shortest (O1 + O2, alt <= 4 m)"),
            ("datasets/case_b.json", "results/result_B_clearance.json", "logs/run_case_b_clearance.jsonl", "results/plots/case_b_clearance.png", "results/plots/case_b_clearance.html", "Case B — Greatest Clearance (O1 + O2, alt <= 4 m)"),
            ("datasets/case_c.json", "results/result_C.json", "logs/run_case_c.jsonl", "results/plots/case_c.png", "results/plots/case_c.html", "Case C — Infeasible (Full Wall)"),
        ]
        for sc, res, lg, png_out, html_out, title in jobs:
            render_plot(sc, res, png_out, title=title)
            render_interactive_html(sc, res, html_out, log_path=lg, title=title)
    else:
        if not (args.scene and args.result):
            parser.error("Provide --all OR --scene and --result.")
        if args.out:
            render_plot(args.scene, args.result, args.out)
        if args.html:
            render_interactive_html(args.scene, args.result, args.html, log_path=args.log)
        if not args.out and not args.html:
            out_base = Path(args.result).with_suffix("")
            render_plot(args.scene, args.result, f"{out_base}.png")
            render_interactive_html(args.scene, args.result, f"{out_base}.html", log_path=args.log)


if __name__ == "__main__":
    main()
