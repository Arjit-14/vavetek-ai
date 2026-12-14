# Autonomous 3D Navigation AI Agent

An AI agent that navigates a virtual point drone from a `start` coordinate to a `goal` coordinate inside a bounded 3D space with axis-aligned box obstacles. The agent uses an LLM for natural-language constraint interpretation and tool selection, while **all route generation, segment-level validation, distinctness checks, infeasibility proofs, and ranking are performed by deterministic Python code**.

---

## Architecture & Workflow

```mermaid
flowchart TD
    CLI["run.py CLI<br/>--scene, --request, --out, --session"] --> Load["Load Scene / Session State<br/>(src/session_io.py)"]
    Load -->|Malformed JSON| ErrOut["Write schema-valid error JSON<br/>(exit code 0)"]
    Load --> Agent["NavigationAgent Loop<br/>(src/agent.py)"]

    Agent <--> LLM["Configurable LLM Client<br/>(src/llm_client.py)<br/>OpenAI-compatible / Gemini / Ollama"]

    Agent --> T1["Tool: update_constraints<br/>(keeps unchanged session rules)"]
    Agent --> T2["Tool: check_feasibility<br/>(proves invalid start/goal, distance, or wall)"]
    Agent --> T3["Tool: plan_and_validate<br/>(1 attempt, max 12; max 3 tool retries)"]
    Agent --> T4["Tool: finish_task<br/>(metrics-backed explanation)"]

    T3 --> Gen["3D Route Generator<br/>(src/planner.py)<br/>direct / corridor_bypass / 3D A*"]
    Gen --> Val["Segment-Level Validator & Distinctness<br/>(src/geometry.py)<br/>bounds, altitude, clearance, distance, >=1.5m"]
    Val --> Rank["Deterministic Ranker<br/>(shortest / clearance + tie-breakers)"]

    T4 --> Schema["Validate against schema/result.schema.json"]
    Schema --> Out["Write result.json + update session.json"]
    Agent -.-> Logs["JSONL Event Logs<br/>(logs/*.jsonl, API-key redacted)"]
```

---

## Setup

Python **3.10+** is recommended (tested on Python 3.12).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure LLM provider (never commit .env or API keys!)
cp .env.example .env
```

### Switching LLM Providers (No Code Changes)
Edit `LLM_PROVIDER` in `.env`:

- **OpenAI-compatible endpoint (including Google Gemini, OpenAI, Groq, etc.)**:
  ```env
  LLM_PROVIDER=openai
  OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  OPENAI_MODEL=gemini-3.5-flash-lite
  OPENAI_API_KEY=<your_api_key>
  ```
- **Local Ollama model**:
  ```env
  LLM_PROVIDER=ollama
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_MODEL=llama3.1
  ```

---

## Running the Agent

Single command interface (always exits with code `0` whenever a schema-valid result file is written):

```bash
# Case A (starts session)
python run.py --scene datasets/case_a.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_A.json \
  --session session.json

# Case B (same session: swaps obstacles to Case B and lowers altitude cap to 4 m)
python run.py --scene datasets/case_a.json \
  --request "Use case B obstacles and limit altitude to 4 m." \
  --out results/result_B.json \
  --session session.json

# Case B greatest clearance (same session: keeps O1, O2, and 4 m cap)
python run.py --scene datasets/case_a.json \
  --request "Now find the route with the greatest clearance among the feasible routes." \
  --out results/result_B_clearance.json \
  --session session.json

# Case C (proven infeasible wall)
python run.py --scene datasets/case_c.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_C.json
```

---

## Running Offline Tests

All tests run **completely offline** using a deterministic `StubLLM` (no internet connection or API key required):

```bash
pytest -v
```

Covered scenarios in [tests/test_agent.py](tests/test_agent.py):
- Exact geometry verification against `examples/sample_result_case_a.json`
- Successful 3-route run + invalid route rejection and retry
- Proven infeasible scene (Case C wall)
- Malformed input JSON (schema-valid `error` output + exit code `0`)
- Simulated tool failures (transient recovery within 3 retries + permanent failure after 3 retries)
- Session constraint persistence, ranking tie-breakers, and API-key redaction in JSONL logs

---

## 3D Route Visualizations (Static PNG + Interactive Animated HTML)

Re-generate all 4 static PNGs and interactive 3D HTML viewers (with **orbit/zoom**, **Play/Pause drone flight animation**, and **agent log timeline**):

```bash
python visualize.py --all
```

Or auto-generate both a 3D PNG and an interactive 3D HTML viewer for **any** custom scene directly from `run.py` by adding `--visualize`:

```bash
python run.py --scene datasets/case_a.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_A.json --visualize
```

Interactive viewers for the 4 public cases (open in any browser):
- `results/plots/case_a.html`
- `results/plots/case_b.html`
- `results/plots/case_b_clearance.html`
- `results/plots/case_c.html`

| Case A — Shortest (`O1`, alt ≤ 9 m) | Case B — Shortest (`O1 + O2`, alt ≤ 4 m) |
|---|---|
| ![Case A Shortest](results/plots/case_a.png) | ![Case B Shortest](results/plots/case_b.png) |

| Case B — Greatest Clearance (`O1 + O2`, alt ≤ 4 m) | Case C — Proven Infeasible (Full Wall) |
|---|---|
| ![Case B Clearance](results/plots/case_b_clearance.png) | ![Case C Infeasible](results/plots/case_c.png) |

---

## Project Structure

- `run.py` — Single-command CLI entry point.
- `visualize.py` — 3D Matplotlib visualizer for scenes, altitude caps, obstacles, and generated routes.
- `src/geometry.py` — Exact 3D point/segment-to-AABB distances, segment-level route validation, and `1.5 m` distinctness check (`0.02 m` sampling).
- `src/planner.py` — Geometric infeasibility prover, multi-strategy 3D route generator (`direct`, `corridor_bypass`, `astar_shortest`, `astar_clearance`), and deterministic ranker.
- `src/session_io.py` — Scene validation, `--session` persistence, `result.schema.json` validation, and secret-redacting JSONL logger.
- `src/llm_client.py` — Config-driven LLM client (OpenAI-compatible + Ollama) with timeouts and bounded retries.
- `src/agent.py` — LLM tool-calling loop with max 12 planning attempts and max 3 tool retries.
- `results/` — Generated outputs for the 4 required public runs.
- `logs/` — JSONL traces of tool calls, retries, validation outcomes, and decision summaries.
- `tests/` — Offline `pytest` test suite.

---

## Assumptions & Known Limitations

- **Point drone & straight segments**: The drone is treated as a 3D point traveling along straight line segments between consecutive waypoints (2–30 waypoints, metres).
- **Exact infeasibility proof scope**: `check_feasibility` mathematically proves infeasibility for invalid start/goal points, straight-line distance exceeding `max_distance`, and axis-aligned cross-section blockages (single or combined obstacles). For complex 3D labyrinths where no simple separating plane exists, the agent honestly reports `not_found` (`budget_exhausted`) rather than guessing `infeasible`.
- **3D A\* grid resolution**: The adaptive 3D grid injects exact start/goal coordinates and inter-obstacle gap midpoints to handle narrow exact-clearance corridors (such as Case B's `1.0 m` gap at `Y = 2.5`), though extremely intricate sub-0.5 m multi-turn mazes in very large rooms could require finer discretization.
- **API key hygiene**: Never commit `.env` or place API keys in the project folder; copy `.env.example` locally when running against live APIs.
