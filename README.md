# Dev-Cognitive-Harness for Physical-Engineering's Last Exam (PLE)

An open-source, resource-bounded autonomous engineering harness designed for the **Google - Agent Harness on Physical-Engineering's Last Exam (PLE)** competition.

## Core Architecture

Rather than relying on unconstrained prompting or unbounded retry loops, `dev-cognitive-harness` combines **seven toggleable, single-variable-ablatable mechanisms** (all controlled via environment flags in `submission.yaml`):

1. **0-Token Deterministic Corpus Indexer (`PLE_ENABLE_CORPUS_INDEXER`)**: Pre-scans workspace documents (`.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.json`, `.yaml`) inside the container before planning, prioritizing hidden governing documents (`addendum`, `submittal`, `rev`, `email`, `geotech`, `survey`, `criteria`, `wage`, `weather`) to prevent recall collapse across 60–90 file engineering packages.
2. **Domain Capacity Polarization (`PLE_ENABLE_DOMAIN_POLARIZATION`)**: Early discipline classification (`mechanical`, `electrical`, `structural`, `civil`) injects focused verification checklists and discipline-specific solver strategies.
3. **Constraint-First Feasibility Gate (`PLE_ENABLE_CONSTRAINT_GATE`)**: Replaces soft prompt reminders with deterministic numerical feasibility assertions (`assert_constraint`) and a pre-submission deliverable audit (`/tmp/_ple_verify_constraints.py`, `.zip` integrity, and `.xlsx` formula-error scanning). Any negative margin blocks finalization until re-solved inside the feasible domain.
4. **Bounded Slot Memory with Apoptosis & Change-Point Reset (`PLE_ENABLE_SLOT_MEMORY`)**: Exposes `pin_fact(key, value)` so verified engineering clauses, limits, and paths survive proactive context compaction (`COMPACT_AT_TOKENS=80000`), while evicting stale diagnostics upon file rewrites or fix-round change-points.
5. **Paid Self-Monitoring & Shadow Reserve Ledger (`PLE_ENABLE_BUDGET_GATE`)**: Tracks per-turn token burn and remaining wall-clock reserve via a dynamic shadow reserve ledger, gating Verifier/Fix rounds on reserve ratio, gap severity, and hard per-task ceilings (`25M` input / `400K` output).
6. **Sequential Shiryaev-Roberts Stagnation Detector (`PLE_ENABLE_STAGNATION_DETECTOR`)**: Online SR recursion ($R_t = (1 + R_{t-1}) e_t$) detects repeated tool calls, recurring errors, or stalled constraint violations and triggers a change-point reset + solver pivot.
7. **Proxy Disagreement-Triggered Verification (`PLE_ENABLE_PROXY_DISAGREEMENT`)**: A 0-token proxy scans deliverable `.xlsx`/`.zip` outputs for uncached formulas (`None`), placeholders, and negative margins/capacities, feeding a prioritized Top-K anomaly list directly to the bounded 12-turn LLM Verifier.

## Repository Structure

- `submission.yaml`: Competition entry manifest targeting `google-cloud/gemini-4-neon`.
- `serve.py`: Async plan-work-verify orchestration server with multimodal `view_image` (with image apoptosis), `pin_fact`, `assert_constraint`, and full task MCP tool bridging.
- `harness.py`: Standalone, unit-tested implementations of `AblationConfig`, `BudgetGate`, `SlotMemoryManager`, `DomainPolarizer`, `ConstraintFeasibilityGate`, and deterministic container commands.
- `artifacts/`: Unpacked dev-set deliverables exported by `eval/run.py`.
- `docs/figures/`: Publication figures for the Stage 1 Kaggle Writeup.
- `WRITEUP.md`: Stage 1 Kaggle Writeup (≤2,000 words).

## License

Apache License 2.0 (see `LICENSE`).
