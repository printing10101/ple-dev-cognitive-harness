# Dev-Cognitive-Harness: Resource-Bounded Engineering Control with Hard-Constraint Feasibility Gating for PLE

> **GitHub Repository**: https://github.com/printing10101/ple-dev-cognitive-harness  
> **Target Stage 2 Model**: `google-cloud/gemini-4-neon` (`reasoning_effort="high"`)  
> **License**: Apache-2.0

---

## 1. Motivation & Core Thesis

Solving real-world physical engineering tasks in **Physical-Engineering's Last Exam (PLE)** fails in two predictable ways when using standard plan–work–verify loops:

1. **Unbounded "Unsigned-Anxiety" Token Blowups**: Without resource-aware verification gating, agents repeatedly re-read 60–90 project files and iterate on minor wording tweaks, blowing past 95M+ input tokens on a single task.
2. **Soft-Prompting Collapse on Hard Physical Constraints & Hidden Addenda**: Asking an LLM via natural-language prompts to respect coupled engineering limits (demand-to-capacity ratios, thermal/hydraulic balance, cable jam ratios, 3D MEP clearance) leads to "fix-one-break-another" oscillations (`hard_pass_rate = 0.0`) and missed governing clauses buried in submittals, geotech surveys, or addenda.

To address both failure modes on the **performance–cost Pareto frontier**, we built `dev-cognitive-harness`—a lightweight, Apache-2.0 autonomous harness combining seven **toggleable, single-variable-ablatable mechanisms** (Figure 1).

![Architecture Diagram](docs/figures/fig1_architecture.png)

---

## 2. Harness Architecture (Five Ablatable Mechanisms)

All mechanisms live in standalone `harness.py` (orchestrated by `serve.py`) and are independently toggled via `submission.yaml` environment flags:

### 2.1 0-Token Deterministic Corpus Indexer (`PLE_ENABLE_CORPUS_INDEXER=1`)
Before invoking `PLANNER`, the harness executes a fast (<10 s), **0-LLM-token** Python pre-scan inside the task container across `.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.json`, and `.yaml` files. Documents matching high-signal governing patterns (`addendum`, `rev`, `submittal`, `rfi`, `email`, `memo`, `criteria`, `geotech`, `soil`, `survey`, `tree`, `wage`, `weather`, `override`) are prioritized as `[HIGH]`, with sheet headers and constraint-bearing lines extracted into `/tmp/_ple_corpus_index.txt` (zero workspace pollution) and injected into `PLANNER` and `WORKER`.

### 2.2 Domain Capacity Polarization (`PLE_ENABLE_DOMAIN_POLARIZATION=1`)
Instead of diluting context across generic multi-discipline checklists, `DomainPolarizer` classifies the dominant discipline (`mechanical`, `electrical`, `structural`, `civil`) from task instructions, workspace tree, and plan, injecting both a focused verification checklist and a discipline-specific **Constraint-First Solver Strategy** (e.g., AABB clash-free routing for 3D MEP; ASCE/AISC DCR $\le 1.0$ checks for structural; ampacity/voltage-drop/jam-ratio bounds for electrical).

### 2.3 NullSpace-Inspired Hard-Constraint Feasibility Gate (`PLE_ENABLE_CONSTRAINT_GATE=1`)
Inspired by exact feasible-subspace projection in computational geometry, we replace soft prompt reminders with two deterministic checks:
- **`assert_constraint(constraint, value, limit, op, unit, source)` tool**: Deterministically computes the exact signed margin (`PASS` vs `VIOLATION`) in Python and stores it in `ConstraintFeasibilityGate`. Any active negative margin blocks finalization.
- **0-Token Deliverable & Script Audit (`run_deterministic_precheck`)**: Before spending a single Verifier LLM turn, the harness runs `/tmp/_ple_verify_constraints.py` (an agent-authored self-check script outside the workspace), scans output `.zip` archives and `.xlsx` sheets for corruption or Excel formula errors (`#REF!`, `#NAME?`, `#DIV/0!`, `#VALUE!`, `#N/A`, `#NUM!`), and executes deliverable `.py` scripts in an isolated `/tmp` directory.

### 2.4 Bounded Slot Memory with Apoptosis & Change-Point Reset (`PLE_ENABLE_SLOT_MEMORY=1`)
`SlotMemoryManager` maintains at most `PLE_MAX_MEMORY_SLOTS=24` structured slots. Verified engineering clauses, weather percentiles, cost caps, and passing constraints pinned via `pin_fact(key, value)` survive proactive history compaction (`COMPACT_AT_TOKENS=80000`, preserving the last 10 messages). Upon file rewrites or fix-round transitions (`on_changepoint`), stale diagnostic error slots are cleared to prevent anchor contamination. Multimodal drawing inspection (`view_image`) applies an analogous **image apoptosis** cap (`MAX_ACTIVE_IMAGES=3`).

### 2.5 Paid Self-Monitoring & Shadow Reserve Ledger (`PLE_ENABLE_BUDGET_GATE=1`)
`BudgetGate` tracks per-turn token burn, cumulative tokens (`25M` input / `400K` output ceilings), and remaining wall-clock reserve via a dynamic **shadow reserve ledger** (`shadow_reserve_ok`), protecting wrap-up turns so tasks never exhaust budget mid-edit while gating Verifier/Fix cycles (up to 3 rounds) on reserve ratio and gap severity ($\ge 0.40$ for rounds 2+).

### 2.6 Sequential Shiryaev-Roberts Stagnation Detector (`PLE_ENABLE_STAGNATION_DETECTOR=1`)
To catch silent dead-end loops (repeated reads or recurring tool errors) before they waste 30+ turns, `SequentialStagnationDetector` runs an online Shiryaev-Roberts recursion ($R_t = (1 + R_{t-1}) e_t$). When $R_t \ge 18$, it resets $R_t$, invokes `memory.on_changepoint()`, and pivots the worker directly to deterministic solver construction.

### 2.7 Proxy Disagreement-Triggered Verification (`PLE_ENABLE_PROXY_DISAGREEMENT=1`)
Under a 12-turn Verifier budget, blindly inspecting 11-sheet workbooks leads to incomplete audits. Before invoking the LLM Verifier, a 0-token proxy scans deliverable `.xlsx`/`.zip` files for uncached formula `None` values, placeholder tokens, and negative margin/capacity cells, feeding a prioritized Top-K disagreement list straight to `VERIFIER`.

---

## 3. Model Selection & Cost-Efficiency Strategy

Our final Stage 2 submission targets **`google-cloud/gemini-4-neon`** via OpenAI Chat Completions with `reasoning_effort="high"` and `MAX_OUTPUT_TOKENS=16000`. Gemini 4 Neon combines strong long-horizon engineering reasoning with automatic prefix caching over a 1M-token window, pairing cleanly with our 80K proactive compaction threshold and `BudgetGate` token caps. Local development and Pareto sweeps were conducted on `deepseek-flash` (deterministic `grading: checks` tasks only; no local LLM judge was needed for scored dev runs).

---

## 4. Empirical Score-vs-Cost Frontier & Cross-Discipline Results

### 4.1 Five-Point Score-vs-Cost Sweep (`heat-rejection-life-cycle-cost`)
To quantify the tradeoff between context retention, token cost, and engineering accuracy, we swept compaction threshold, turn budget, and slot memory on `heat-rejection-life-cycle-cost` (Mechanical/HVAC, `deepseek-flash`):

| Configuration | Input Tokens | Cached Tokens | Output Tokens | Wall Time | Official Score | Outcome |
|---|---:|---:|---:|---:|---:|---|
| 32K compact / 45 turns | 2.78M | 2.58M | 103K | 641 s | 0.000 | `ERR_NO_SUBMISSION` (too tight) |
| 55K compact / 90 turns | 6.39M | 6.02M | 150K | 1117 s | 0.214 | `valid=1.0` |
| 55K compact / 110t + pacing | 9.86M | 9.21M | 171K | 1202 s | 0.200 | `valid=1.0` |
| **80K + `pin_fact` + `BudgetGate`** | **13.39M** | **12.65M** | **245K** | **2266 s** | **0.229** | **`valid=1.0` (7.1x cheaper than unbounded)** |
| 120K / unbounded baseline | 95.58M | 93.09M | 1.15M | 9387 s | 0.321 | `valid=1.0`, runaway token blowup |

Enabling `BudgetGate` + 80K compaction + `pin_fact` achieves **71% of the unbounded score at 14% of the input-token cost (7.1x reduction)** and **94.5% cache hit rate** (Figure 2).

![Score vs Cost Frontier](docs/figures/fig2_score_vs_cost.png)

### 4.2 Cross-Discipline Bounded Baseline
We further evaluated our bounded harness (with `ConstraintFeasibilityGate`) across Structural, Electrical, and 3D MEP tasks under the 25M input cap:

| Discipline | Task ID | Input (Cached) | Output | Wall Time | Score | Key Diagnostic |
|---|---|---:|---:|---:|---:|---|
| Mechanical | `heat-rejection-life-cycle-cost` | 13.39M (12.65M) | 245K | 2266 s | **0.229** | `valid=1.0`, cost-controlled |
| Structural | `wind-diaphragm-shear` (v1 baseline) | 7.53M (7.27M) | 155K | 1176 s | 0.140 | `parse_ok=true`, precision 96.3%, recall 51.5% |
| Structural | **`wind-diaphragm-shear` (+Indexer/Coverage/P11)** | **7.72M (7.14M)** | **255K** | **2057 s** | **0.190** | **+36.4% score, recall 65.4% (+15.4 pp), prec 97.1%** |
| Electrical | `mv-conveyance-study` | 10.81M (10.18M) | 201K | 1860 s | **0.126** | `parse_ok=true`, precision 100%, recall 53.8% |
| Mechanical (3D) | `data-hall-mep-routing` | 5.27M (5.14M) | 198K | 1215 s | 0.000 | `valid=1.0`, 33 `view_image` calls, `ERR_CLASH` |

---

## 5. Failure Breakdown & Targeted Mitigations

Decomposing our measured deterministic runs exposes a sharp, actionable pattern (Figure 3):

1. **Format/Schema Validity is Solved (100% `parse_ok`, 0 parse errors)** and **Register Precision is 96.3%–100%** (e.g., 26/27 matched rows on `wind-diaphragm-shear`, 39/39 zero-wrong rows on `mv-conveyance-study`).
2. **Primary Bottleneck — Hidden-Document Recall (~29%–54%)**: On `mv-conveyance-study` (89 input files), the agent located only 2 of 7 hidden governing findings (missing SWBP, soil type, water depth, ACF, and tree survey), capping `register_recall_hard` at 53.8% and zeroing downstream takeoff/cost rollups. Similarly, `wind-diaphragm-shear` achieved 51.5% hard recall. This directly motivated adding our **0-Token Deterministic Corpus Indexer** (`PLE_ENABLE_CORPUS_INDEXER=1`) before Stage 2 submission.
3. **Secondary Bottleneck — Coupled Hard-Constraint Violations & 3D Spatial Clashes**: On `mv-conveyance-study`, `ConstraintFeasibilityGate` actively caught deliverable audit failures at 0 Verifier tokens (`precheck_r0`) and verified 7 hard constraints (ampacity, pulling tension, sidewall bearing pressure, conduit fill, jam ratio), while `data-hall-mep-routing` confirmed that 3D IFC routing requires explicit AABB clearance-map solvers rather than coordinate guesswork.
4. **Dev-Set Coverage Disclosure**: Due to personal local API budget constraints, 4 representative deterministic tasks were executed locally (3 scored tasks exported in `artifacts/`), while the remaining 25 dev tasks were left unrun and count as 0 on the dev set.

![Failure Breakdown](docs/figures/fig3_failure_breakdown.png)

---

## 6. Verification & Reproducibility

- **Unit & Subprocess Tests (`8/8` passing)**: Verified `BudgetGate` reserve/shadow-ledger gating, `SlotMemoryManager` apoptosis and change-point reset, `DomainPolarizer` classification, `ConstraintFeasibilityGate` margin assertions, `SequentialStagnationDetector` SR alarms (with full-argument MD5 hashing), `DocumentCoverageTracker` unread `[HIGH]` auditing, streaming chunk aggregation (`call_model_streaming` keepalive for `gemini-4-neon`), isolated `/tmp` execution, and real subprocess execution of `build_deliverable_audit_cmd()`, `build_corpus_index_cmd()`, and `build_proxy_disagreement_cmd()` (including 0-token IFC AABB clash detection).
- **Clean Packaging & Security**: All API keys remain strictly outside the repository; `submission.yaml` declares `google-cloud/gemini-4-neon` with zero credentials, full MCP tool bridging (`MCPRegistry`), and single-variable ablation switches for reproducible post-competition analysis.
