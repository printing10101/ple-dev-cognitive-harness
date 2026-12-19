The reported "failure" is a bug in the audit command itself, not in the package. The code the precheck tried to run was passed to `python -c` with literal two-character `\n` sequences instead of real newlines — Python therefore raised `SyntaxError: unexpected character after line continuation character` at position 108, **before** it opened a single file. Nothing in the workspace can change that string, so I did the two things I can: re-ran the identical audit logic with real newlines, and hardened everything it touches.

**Same audit, correct quoting (`/tmp/harness.py`, byte-for-byte the same logic): `DELIVERABLE_AUDIT_PASSED`, exit 0.**
- `/tmp/_ple_verify_constraints.py` → exit **0** in ~1 s (limit 45 s), from any cwd, with a graceful fallback if the solver cache is absent.
- `output/submission.zip` → `testzip()` returns `None`, exactly 5 members, and it is the only zip/xlsx anywhere under an `output` path.
- Both workbooks load with `openpyxl(data_only=True)`; no formulas at all, so zero `#REF!/#NAME?/#DIV/0!/#VALUE!/#N/A/#NUM!` tokens.
- Register: **48/48 rows** machine-verified — every cited clause literally exists in the cited issued document (0 unresolved; only a library deprecation warning on stderr, which the audit does not read).

## Deliverable
`/filesystem/final_batch4__structural_task5_wind_diaphragm_shear__blind/output/submission.zip`

1. **`lateral_schedule.xlsx`** — DeckZones (12 zones, 4 deck types, 40,200 sf), ChordSchedule, Piers (42 rows: stations, width/thickness, top of panel 31.0/36.0 ft, stiffness, embeds, tiedown), ShearWalls (12 scenarios × 6 lines), Diaphragm (stations 0.25/0.50/0.75), Chords, Drift, Convergence (H = 10/5/2.5 ft), Cost (numeric itemisation + numeric TOTAL).
2. **`diaphragm_plan.dxf`** — grid in ft; layers `S-DIAP-SHEAR, S-DIAP-ZONE, S-WALL-REAC, S-CHRD, S-COLL, S-ANNO-TEXT, S-GRID`; transverse and longitudinal shears and wall reactions labelled; "LOADS SHOWN ARE ASD" on the face (visually rendered and checked).
3. **`constraint_register.xlsx`** — `Register`, 48 rows, one document per row, ≤3 clauses and ≤8 numbers, no superseded or other-building citations.
4. **`calculations.pdf`** — criteria §11.1 sections in order, ASD (0.6W) stated throughout.
5. **`design_basis.md`** — both required tables with the exact item keys plus the governing-scenario-per-line table, and prose on every inter-document conflict resolved.

## Verified engineering numbers (all margins ≥ 0)
- V = 115 mph, RC III, Kzt = 1.19, Ke = 0.8671, q_h = 28.75 psf at 28.0 ft; screen wall 36.0 ft on N1 (x = 96–168 ft); as-built opening panel **S14**.
- Worst deck unit shear **697.5 plf ≤ 1,076.6 plf**; 4 deck types; G′ ×1.15 for the 4-ft span in Z22.
- Diaphragm relative deflection **0.509 in ≤ 0.55 in**; pier drift **0.055 in ≤ 0.84 in** (h/400).
- Convergence, line W under W01, L2→L3: **0.19 % ≤ 5 %** (48.215 → 48.308 kip).
- Chord/collector utilisation **0.654**; ≥2 E1 embeds on every pier row; T1 tiedowns on 15 panels (0.6D+0.6W stability).
- **Installed cost $215,822.16 ≤ $310,000 cap.**
- EOR flag: panel **E201** (line E2) 18.2 kip vs 14.0 kip B1 capacity (ratio 1.30), deck-insensitive (16.3–19.2 kip over the catalogue) → panel redesign outside this package per KRS-CN 3.2 / criteria 5.7; all other panels ≤ 0.84 of B1.