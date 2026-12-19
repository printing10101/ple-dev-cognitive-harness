"""Developmental & Cognitive-Economics Harness modules for PLE.

Implements three toggleable, single-variable-ablatable mechanisms derived from
resource-bounded cognitive control and developmental agent theory:
1. BudgetGate (Paid Self-Monitoring & Reserve Gating): avoids unsigned-anxiety
   verification loops by gating expensive verification/fix rounds on remaining
   time reserve and diagnostic severity.
2. SlotMemoryManager (Slot Apoptosis & Change-Point Reset): maintains a bounded
   set of active engineering constraint slots and evicts stale error/draft
   slots upon plan revision or deliverable rewrite.
3. DomainPolarizer (Capacity Competition / Polarization): detects the dominant
   engineering discipline early and concentrates verification checklists on it
   instead of diluting context across all four disciplines.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import os
import re
from typing import Iterable


def _env_flag(name: str, default: bool = True) -> bool:
  raw = os.environ.get(name)
  if raw is None:
    return default
  return raw.strip().lower() not in ("0", "false", "no", "off", "")


@dataclass(frozen=True)
class AblationConfig:
  """Feature flags for controlled single-variable ablation studies."""

  enable_budget_gate: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_BUDGET_GATE", True)
  )
  enable_slot_memory: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_SLOT_MEMORY", True)
  )
  enable_domain_polarization: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_DOMAIN_POLARIZATION", True)
  )
  enable_exec_precheck: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_EXEC_PRECHECK", True)
  )
  enable_constraint_gate: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_CONSTRAINT_GATE", True)
  )
  enable_corpus_indexer: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_CORPUS_INDEXER", True)
  )
  enable_stagnation_detector: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_STAGNATION_DETECTOR", True)
  )
  enable_proxy_disagreement: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_PROXY_DISAGREEMENT", True)
  )
  enable_coverage_audit: bool = field(
      default_factory=lambda: _env_flag("PLE_ENABLE_COVERAGE_AUDIT", True)
  )
  max_memory_slots: int = field(
      default_factory=lambda: int(os.environ.get("PLE_MAX_MEMORY_SLOTS", "24"))
  )
  max_task_input_tokens: int = field(
      default_factory=lambda: int(
          os.environ.get("PLE_MAX_TASK_INPUT_TOKENS", "25000000")
      )
  )
  max_task_output_tokens: int = field(
      default_factory=lambda: int(
          os.environ.get("PLE_MAX_TASK_OUTPUT_TOKENS", "400000")
      )
  )


@dataclass(frozen=True)
class VerificationDecision:
  """Decision emitted by BudgetGate before running a verifier/fix cycle."""

  should_verify: bool
  should_fix: bool
  reason: str
  max_fix_rounds: int


class BudgetGate:
  """Resource-aware self-monitoring gate (P06 Paid Self-Monitoring).

  Prevents 'unsigned anxiety' loops where an agent repeatedly triggers heavy
  verification/fix cycles without enough time reserve or marginal benefit.
  """

  def __init__(
      self,
      *,
      enabled: bool = True,
      min_verify_sec: float = 120.0,
      min_fix_sec: float = 180.0,
      base_max_fix_rounds: int = 2,
      max_input_tokens: int = 15_000_000,
      max_output_tokens: int = 300_000,
  ) -> None:
    self.enabled = enabled
    self.min_verify_sec = min_verify_sec
    self.min_fix_sec = min_fix_sec
    self.base_max_fix_rounds = base_max_fix_rounds
    self.max_input_tokens = max_input_tokens
    self.max_output_tokens = max_output_tokens
    self.input_tokens_used = 0
    self.output_tokens_used = 0
    self.turns_completed = 0
    self.verify_calls = 0
    self.fix_rounds = 0

  def add_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
    """Accumulates token usage and turn count across all roles in a task."""
    self.input_tokens_used += max(0, prompt_tokens)
    self.output_tokens_used += max(0, completion_tokens)
    self.turns_completed += 1

  def shadow_reserve_ok(self, reserve_turns: int = 8) -> bool:
    """P06 v6.0 shadow reserve ledger: checks if budget covers N wrap-up turns."""
    if not self.enabled or self.turns_completed < 4:
      return True
    avg_in = self.input_tokens_used / max(1, self.turns_completed)
    avg_out = self.output_tokens_used / max(1, self.turns_completed)
    proj_in = self.input_tokens_used + reserve_turns * avg_in
    proj_out = self.output_tokens_used + reserve_turns * avg_out
    return proj_in <= self.max_input_tokens and proj_out <= self.max_output_tokens

  def token_budget_exhausted(self, threshold: float = 1.0) -> bool:
    """Returns True if input or output token usage exceeds threshold * cap."""
    if not self.enabled:
      return False
    return (
        self.input_tokens_used >= self.max_input_tokens * threshold
        or self.output_tokens_used >= self.max_output_tokens * threshold
    )

  @staticmethod
  def estimate_gap_severity(verifier_reply: str) -> float:
    """Estimates normalized gap severity in [0.0, 1.0] from verifier text."""
    text = (verifier_reply or "").strip()
    if not text:
      return 0.5
    if text.strip("*_. \r\n\t").upper() == "PASS":
      return 0.0
    items = re.findall(r"(?m)^\s*(?:\d+\.|[-*])\s+", text)
    critical = len(
        re.findall(
            r"\b(missing|wrong|error|fail|clash|mismatch|invalid|not found)\b",
            text,
            re.I,
        )
    )
    score = 0.25 + 0.15 * min(len(items), 4) + 0.10 * min(critical, 3)
    return min(1.0, score)

  def decide_before_verify(
      self, remaining_sec: float, total_sec: float
  ) -> VerificationDecision:
    """Decides whether to invoke the verifier given remaining time reserve."""
    if not self.enabled:
      ok = remaining_sec >= self.min_verify_sec
      return VerificationDecision(
          should_verify=ok,
          should_fix=ok,
          reason="gate_disabled",
          max_fix_rounds=self.base_max_fix_rounds,
      )
    reserve_ratio = remaining_sec / max(total_sec, 1.0)
    if self.token_budget_exhausted(0.90):
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=(
              f"token_budget_exhausted(in={self.input_tokens_used},"
              f"out={self.output_tokens_used})"
          ),
          max_fix_rounds=0,
      )
    if remaining_sec < self.min_verify_sec:
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=f"low_reserve({remaining_sec:.0f}s<{self.min_verify_sec:.0f}s)",
          max_fix_rounds=0,
      )
    # Tight reserve: allow verification but cap fix rounds to 1 to avoid timeout.
    max_rounds = 1 if reserve_ratio < 0.20 else self.base_max_fix_rounds
    return VerificationDecision(
        should_verify=True,
        should_fix=remaining_sec >= self.min_fix_sec,
        reason=f"reserve_ok(ratio={reserve_ratio:.2f})",
        max_fix_rounds=max_rounds,
    )

  def decide_after_verify(
      self,
      verifier_reply: str,
      remaining_sec: float,
      round_idx: int,
      max_rounds: int,
  ) -> VerificationDecision:
    """Decides whether diagnostic severity justifies paying for a fix round."""
    self.verify_calls += 1
    severity = self.estimate_gap_severity(verifier_reply)
    if severity == 0.0:
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason="verifier_passed",
          max_fix_rounds=max_rounds,
      )
    if not self.enabled:
      can_fix = (
          round_idx < max_rounds and remaining_sec >= self.min_verify_sec
      )
      return VerificationDecision(
          should_verify=False,
          should_fix=can_fix,
          reason="gate_disabled",
          max_fix_rounds=max_rounds,
      )
    if round_idx >= max_rounds:
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=f"max_rounds_reached({round_idx})",
          max_fix_rounds=max_rounds,
      )
    if remaining_sec < self.min_fix_sec:
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=f"insufficient_fix_reserve({remaining_sec:.0f}s)",
          max_fix_rounds=max_rounds,
      )
    if self.token_budget_exhausted(0.80) or not self.shadow_reserve_ok(
        reserve_turns=10
    ):
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=(
              f"token_fix_cap(in={self.input_tokens_used},"
              f"out={self.output_tokens_used},turns={self.turns_completed})"
          ),
          max_fix_rounds=max_rounds,
      )
    # Marginal value check: on second+ round, only pay for fix if severity >= 0.4.
    if round_idx >= 1 and severity < 0.4:
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=f"low_marginal_severity({severity:.2f})",
          max_fix_rounds=max_rounds,
      )
    self.fix_rounds += 1
    return VerificationDecision(
        should_verify=True,
        should_fix=True,
        reason=f"severity_justified({severity:.2f})",
        max_fix_rounds=max_rounds,
    )


@dataclass
class MemorySlot:
  """Single bounded engineering constraint or observation slot."""

  key: str
  content: str
  kind: str  # "anchor" (hard spec/path) | "diagnostic" (transient gap/error)
  step: int
  pinned: bool = False


class SlotMemoryManager:
  """Bounded working memory with slot apoptosis and change-point reset.

  Combines P06 memory slot metabolic bound (evicting stale non-pinned slots)
  with P09 change-point reset (clearing stale diagnostic slots when a major
  plan revision or deliverable rewrite invalidates prior context).
  """

  def __init__(self, *, enabled: bool = True, max_slots: int = 12) -> None:
    self.enabled = enabled
    self.max_slots = max(2, max_slots)
    self.slots: dict[str, MemorySlot] = {}
    self.step = 0
    self.evicted_count = 0
    self.reset_count = 0

  def record(
      self, key: str, content: str, *, kind: str = "anchor", pinned: bool = False
  ) -> None:
    """Inserts or updates a memory slot and enforces the capacity bound."""
    self.step += 1
    clean = " ".join((content or "").split())[:400]
    if not clean:
      return
    self.slots[key] = MemorySlot(
        key=key,
        content=clean,
        kind=kind,
        step=self.step,
        pinned=pinned,
    )
    if self.enabled:
      self._enforce_apoptosis()

  def pin_fact(self, key: str, value: str) -> str:
    """Pins a verified engineering fact so it survives history compaction."""
    clean_key = re.sub(r"[^A-Za-z0-9_.:-]", "_", (key or "").strip())[:64]
    if not clean_key:
      return "error: key must be non-empty"
    self.record(clean_key, value, kind="anchor", pinned=True)
    return f"pinned fact `{clean_key}` ({len(self.slots)}/{self.max_slots} active slots)"

  def _enforce_apoptosis(self) -> None:
    """Evicts oldest non-pinned slots when active count exceeds max_slots."""
    while len(self.slots) > self.max_slots:
      candidates = [s for s in self.slots.values() if not s.pinned]
      if not candidates:
        candidates = list(self.slots.values())
      # Evict diagnostics before anchors, then oldest step first.
      candidates.sort(key=lambda s: (0 if s.kind == "diagnostic" else 1, s.step))
      victim = candidates[0]
      del self.slots[victim.key]
      self.evicted_count += 1

  def on_changepoint(self, reason: str = "plan_revision") -> int:
    """Clears transient diagnostic slots on plan/solution change-point."""
    if not self.enabled:
      return 0
    stale = [k for k, s in self.slots.items() if s.kind == "diagnostic"]
    for k in stale:
      del self.slots[k]
    if stale:
      self.reset_count += 1
      self.record(
          f"changepoint_{self.reset_count}",
          f"Reset {len(stale)} stale diagnostic slots ({reason}).",
          kind="anchor",
          pinned=False,
      )
    return len(stale)

  def format_context(self) -> str:
    """Formats active memory slots into a compact prompt block."""
    if not self.enabled or not self.slots:
      return ""
    ordered = sorted(self.slots.values(), key=lambda s: (not s.pinned, s.step))
    lines = ["Active engineering constraints & state slots:"]
    for slot in ordered:
      tag = "PINNED" if slot.pinned else slot.kind.upper()
      lines.append(f"- [{tag}] {slot.key}: {slot.content}")
    return "\n".join(lines)


class DomainPolarizer:
  """Early discipline detection and capacity polarization (P06 Sec 7.2)."""

  _KEYWORDS: dict[str, tuple[str, ...]] = {
      "mechanical": (
          "mep",
          "chilled",
          "piping",
          "duct",
          "hvac",
          "sprinkler",
          "cooling",
          "valve",
          "pump",
          "thermal",
          "fire-resistance",
          "tank",
          "clash",
          "cooling tower",
          "condenser",
          "heat rejection",
          "wet-bulb",
          "wet bulb",
          "chiller",
          "ashrae",
          "psychrometric",
          "evaporation",
          "blowdown",
          "cycles of concentration",
          "ct_schedule",
          "ct_calc",
          "ct_heat",
      ),
      "electrical": (
          "voltage",
          "ampacity",
          "cable",
          "breaker",
          "panelboard",
          "switchboard",
          "transformer",
          "switchgear",
          "nec",
          "load calc",
          "short-circuit",
          "grounding",
          "energization",
          "conveyance",
          "feeder",
          "conduit",
          "duct bank",
          "13.8 kv",
          "division 26",
      ),
      "structural": (
          "beam",
          "column",
          "slab",
          "seismic",
          "lateral",
          "wind load",
          "gravity load",
          "steel",
          "rebar",
          "concrete",
          "aisc",
          "aci",
          "asce",
          "eor",
          "diaphragm",
          "shear wall",
          "shear-wall",
          "roof deck",
          "pier",
          "chord",
          "collector",
          "deflection",
          "drift",
          "tilt-up",
      ),
      "civil": (
          "grading",
          "drainage",
          "footing",
          "foundation",
          "settlement",
          "bearing",
          "site layout",
          "stormwater",
          "earthwork",
          "elevation",
          "slope",
      ),
  }

  _CHECKLISTS: dict[str, str] = {
      "mechanical": (
          "Focus checks on: 3D spatial clash clearance (pipes/ducts/beams/"
          "sprinklers), thermal/hydraulic/flow/LCC balance, ASHRAE/vendor "
          "parameter extraction from source docs, DXF layers/entities, Excel "
          "sheets/formulas, SI/IP unit consistency, and exact deliverable paths."
      ),
      "electrical": (
          "Focus checks on: kVA/kW/ampacity & voltage-drop math, breaker/cable "
          "sizing tables, NEC/IEEE clause citations, and single-line consistency."
      ),
      "structural": (
          "Focus checks on: load combinations, member capacity vs demand ratios, "
          "deflection/drift limits, and exact drawing/review-comment traceability."
      ),
      "civil": (
          "Focus checks on: bearing capacity & settlement bounds, positive "
          "drainage slopes, cut/fill balance, and coordinate/elevation datum match."
      ),
      "general": (
          "Focus checks on: exact deliverable paths, numerical recomputation "
          "from source files, unit consistency, and completeness."
      ),
  }

  _SOLVER_HINTS: dict[str, str] = {
      "mechanical": (
          "Encode thermal/hydraulic/LCC balance and capacity margins (>= 0) in a "
          "Python solver (scipy/LP/grid search) before writing deliverables; for "
          "3D IFC/MEP routing, build an AABB obstacle clearance map and route "
          "only through clash-free corridors."
      ),
      "electrical": (
          "Encode kVA/kW demand, ampacity derating, voltage-drop limits, and "
          "short-circuit/breaker ratings as explicit Python inequality checks "
          "so every selected conductor/equipment lies strictly in the feasible set."
      ),
      "structural": (
          "Encode ASCE/AISC/ACI load combinations, diaphragm/member demand-to-"
          "capacity ratios (DCR <= 1.0), and drift/deflection limits in a Python "
          "solver so every governing member passes with non-negative margin."
      ),
      "civil": (
          "Encode bearing capacity, settlement, hydraulic/drainage slope, and "
          "cut/fill balance bounds as explicit Python constraints and solve "
          "inside the feasible region before exporting drawings/tables."
      ),
      "general": (
          "Formulate all governing engineering requirements as explicit Python "
          "equalities/inequalities and solve inside the feasible domain before "
          "exporting final deliverables."
      ),
  }

  def __init__(self, *, enabled: bool = True) -> None:
    self.enabled = enabled

  def detect_domain(self, *texts: Iterable[str] | str) -> str:
    """Classifies the dominant engineering discipline from task/plan text."""
    if not self.enabled:
      return "general"
    joined = " ".join(
        t if isinstance(t, str) else " ".join(t) for t in texts if t
    ).lower()
    scores: dict[str, int] = {}
    for domain, kws in self._KEYWORDS.items():
      scores[domain] = sum(joined.count(kw) for kw in kws)
    best_domain, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_domain if best_score > 0 else "general"

  def checklist_for(self, domain: str) -> str:
    """Returns the polarized verification checklist for the detected domain."""
    if not self.enabled:
      return self._CHECKLISTS["general"]
    return self._CHECKLISTS.get(domain, self._CHECKLISTS["general"])

  def solver_hint_for(self, domain: str) -> str:
    """Returns the constraint-first solver guidance for the detected domain."""
    if not self.enabled:
      return self._SOLVER_HINTS["general"]
    return self._SOLVER_HINTS.get(domain, self._SOLVER_HINTS["general"])


@dataclass
class ConstraintRecord:
  """Single hard engineering constraint evaluated deterministically."""

  name: str
  value: float
  limit: float
  op: str
  unit: str
  source: str
  margin: float
  passed: bool


class ConstraintFeasibilityGate:
  """Deterministic hard-constraint feasibility gate (NullSpace-inspired).

  Replaces soft prompt-only reminders with explicit numerical feasibility
  assertions so negative margins are caught deterministically before paying
  for LLM verification or submitting infeasible designs.
  """

  _VALID_OPS = (">=", "<=", ">", "<", "==", "!=")

  def __init__(self, *, enabled: bool = True) -> None:
    self.enabled = enabled
    self.records: dict[str, ConstraintRecord] = {}

  def assert_constraint(
      self,
      name: str,
      value: float,
      limit: float,
      op: str = ">=",
      *,
      unit: str = "",
      source: str = "",
      tol: float = 1e-6,
  ) -> tuple[bool, str]:
    """Evaluates and records a hard constraint, returning (passed, message)."""
    clean_name = re.sub(r"[^A-Za-z0-9_.:/-]", "_", (name or "").strip())[:80]
    if not clean_name:
      return False, "error: constraint name must be non-empty"
    op_clean = (op or "").strip()
    if op_clean not in self._VALID_OPS:
      return (
          False,
          f"error: unsupported op {op_clean!r}; use one of {self._VALID_OPS}",
      )
    val = float(value)
    lim = float(limit)
    eps = max(0.0, float(tol))
    if op_clean == ">=":
      margin = val - lim
      passed = val >= lim - eps
    elif op_clean == "<=":
      margin = lim - val
      passed = val <= lim + eps
    elif op_clean == ">":
      margin = val - lim
      passed = val > lim
    elif op_clean == "<":
      margin = lim - val
      passed = val < lim
    elif op_clean == "==":
      margin = eps - abs(val - lim)
      passed = abs(val - lim) <= eps
    else:  # !=
      margin = abs(val - lim)
      passed = abs(val - lim) > eps

    rec = ConstraintRecord(
        name=clean_name,
        value=val,
        limit=lim,
        op=op_clean,
        unit=(unit or "").strip()[:32],
        source=(source or "").strip()[:120],
        margin=margin,
        passed=passed,
    )
    self.records[clean_name] = rec
    status = "PASS" if passed else "VIOLATION"
    unit_s = f" {rec.unit}" if rec.unit else ""
    msg = (
        f"[{status}] {rec.name}: {val:g}{unit_s} {op_clean} {lim:g}{unit_s} "
        f"(margin={margin:+.6g}{unit_s})"
    )
    if not passed:
      msg += " — INFEASIBLE: project/re-solve into feasible domain before finalizing."
    return passed, msg

  def violations(self) -> list[ConstraintRecord]:
    if not self.enabled:
      return []
    return [r for r in self.records.values() if not r.passed]

  def all_passed(self) -> bool:
    return not self.violations()

  def format_summary(self) -> str:
    if not self.enabled or not self.records:
      return ""
    passed_cnt = sum(1 for r in self.records.values() if r.passed)
    failed = self.violations()
    lines = [
        f"Hard-Constraint Feasibility Gate ({passed_cnt}/{len(self.records)} passed):"
    ]
    for r in self.records.values():
      tag = "PASS" if r.passed else "VIOLATION"
      u = f" {r.unit}" if r.unit else ""
      src = f" [{r.source}]" if r.source else ""
      lines.append(
          f"- [{tag}] {r.name}: {r.value:g}{u} {r.op} {r.limit:g}{u} "
          f"(margin={r.margin:+.6g}{u}){src}"
      )
    if failed:
      lines.append(
          f"BLOCKED: {len(failed)} hard constraint(s) currently violated."
      )
    return "\n".join(lines)


def build_isolated_py_check_cmd(script_paths: Iterable[str]) -> str:
  """Builds a bash command to run .py deliverables in an isolated /tmp dir."""
  quoted = " ".join(f'"{p}"' for p in script_paths)
  return (
      "TMPD=$(mktemp -d /tmp/ple_precheck_XXXXXX) && trap 'rm -rf \"$TMPD\"' EXIT; "
      f"for f in {quoted}; do "
      "if [ -f \"$f\" ]; then "
      "echo \"=== PRECHECK $f ===\"; "
      "(cd \"$TMPD\" && timeout 45 python3 \"$f\") || exit 1; "
      "fi; done"
  )


def build_deliverable_audit_cmd(
    verify_script: str = "/tmp/_ple_verify_constraints.py",
) -> str:
  """Builds a fast deterministic audit command for /tmp constraint script + zips/xlsx."""
  py_code = (
      "import io, os, subprocess, sys, zipfile\n"
      f"vs = {verify_script!r}\n"
      "errs = []\n"
      "if os.path.isfile(vs):\n"
      "    r = subprocess.run([sys.executable, vs], capture_output=True, text=True, timeout=45)\n"
      "    print('=== VERIFY_CONSTRAINTS ===')\n"
      "    if r.stdout: print(r.stdout[-1500:])\n"
      "    if r.returncode != 0:\n"
      "        errs.append(f'{vs} failed (exit {r.returncode}): {(r.stderr or r.stdout)[-1000:]}')\n"
      "bad_tokens = {'#REF!', '#NAME?', '#DIV/0!', '#VALUE!', '#N/A', '#NUM!'}\n"
      "try:\n"
      "    import openpyxl\n"
      "except Exception:\n"
      "    openpyxl = None\n"
      "def check_xlsx(data, label):\n"
      "    if openpyxl is None: return\n"
      "    try:\n"
      "        wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)\n"
      "        for ws in wb.worksheets:\n"
      "            for row in ws.iter_rows(values_only=True):\n"
      "                for v in row:\n"
      "                    if isinstance(v, str) and v.strip() in bad_tokens:\n"
      "                        errs.append(f'{label}:{ws.title} contains Excel error {v.strip()}')\n"
      "                        return\n"
      "    except Exception as e:\n"
      "        errs.append(f'{label} unreadable xlsx: {e}')\n"
      "for root, dirs, files in os.walk('.'):\n"
      "    dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venv', '__pycache__', 'node_modules')]\n"
      "    rel_root = os.path.relpath(root, '.')\n"
      "    in_output = ('output' in rel_root.lower()) or rel_root == '.'\n"
      "    if not in_output: continue\n"
      "    for fn in sorted(files):\n"
      "        p = os.path.join(root, fn)\n"
      "        low = fn.lower()\n"
      "        if low.endswith('.zip'):\n"
      "            try:\n"
      "                with zipfile.ZipFile(p) as zf:\n"
      "                    bad = zf.testzip()\n"
      "                    if bad: errs.append(f'{p}: corrupt zip entry {bad}')\n"
      "                    for name in zf.namelist():\n"
      "                        if name.lower().endswith('.xlsx'):\n"
      "                            check_xlsx(zf.read(name), f'{p}!{name}')\n"
      "            except Exception as e:\n"
      "                errs.append(f'{p} unreadable zip: {e}')\n"
      "        elif low.endswith('.xlsx') and ('output' in rel_root.lower() or 'submission' in low):\n"
      "            with open(p, 'rb') as fh: check_xlsx(fh.read(), p)\n"
      "if errs:\n"
      "    print('DELIVERABLE_AUDIT_FAILED:\\n' + '\\n'.join(errs[:15]))\n"
      "    sys.exit(1)\n"
      "print('DELIVERABLE_AUDIT_PASSED')\n"
  )
  b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
  return f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\""


class SequentialStagnationDetector:
  """P03 v2.0 Shiryaev-Roberts e-detector for online stagnation/loop detection.

  Maintains a sequential SR statistic R_t = (1 + R_{t-1}) * e_t over tool
  outcomes (repeated signatures, tool errors, constraint violations vs
  productive progress). When R_t >= threshold, fires a change-point alarm and
  resets R_t to prevent multi-turn dead-end loops.
  """

  def __init__(self, *, enabled: bool = True, threshold: float = 18.0) -> None:
    self.enabled = enabled
    self.threshold = max(2.0, float(threshold))
    self.sr_stat = 0.0
    self.alarms = 0
    self._recent_sigs: list[str] = []

  def observe(
      self,
      signature: str,
      *,
      is_error: bool = False,
      is_progress: bool = False,
  ) -> tuple[bool, str]:
    """Updates SR statistic and returns (alarm_triggered, diagnostic_note)."""
    if not self.enabled:
      return False, ""
    sig = (signature or "").strip()[:120]
    repeated = bool(sig and sig in self._recent_sigs[-4:])
    if sig:
      self._recent_sigs.append(sig)
      if len(self._recent_sigs) > 12:
        self._recent_sigs.pop(0)

    if is_progress and not is_error and not repeated:
      e_val = 0.40
    elif is_error and repeated:
      e_val = 2.60
    elif repeated:
      e_val = 2.10
    elif is_error:
      e_val = 1.80
    else:
      e_val = 0.70

    self.sr_stat = min(1e6, (1.0 + self.sr_stat) * e_val)
    if self.sr_stat >= self.threshold:
      peak = self.sr_stat
      self.sr_stat = 0.0
      self.alarms += 1
      return (
          True,
          f"SR stagnation alarm #{self.alarms} (R={peak:.1f}>={self.threshold:.1f}, "
          f"repeated={repeated}, error={is_error})",
      )
    return False, ""


def build_proxy_disagreement_cmd(max_items: int = 15) -> str:
  """P11 proxy disagreement-triggered audit command (0-token).

  Scans deliverable .xlsx (including inside .zip) and .csv/.json outputs for
  high-risk proxy anomalies (uncached formula None values, placeholder tokens,
  negative margins/capacities) and prints a prioritized Top-K disagreement list
  for the bounded LLM Verifier to inspect directly.
  """
  py_code = (
      "import io, os, re, zipfile\n"
      f"max_items = {int(max_items)}\n"
      "ph_re = re.compile(r'\\b(TBD|TODO|PLACEHOLDER|INSERT|XXX)\\b', re.I)\n"
      "neg_hdr_re = re.compile(r'margin|capacity|clearance|allowable|cost|qty|quantity|count|ratio|safety', re.I)\n"
      "findings = []\n"
      "try:\n"
      "    import openpyxl\n"
      "except Exception:\n"
      "    openpyxl = None\n"
      "def scan_xlsx(data, label):\n"
      "    if openpyxl is None: return\n"
      "    try:\n"
      "        wb_f = openpyxl.load_workbook(io.BytesIO(data), data_only=False)\n"
      "        wb_v = openpyxl.load_workbook(io.BytesIO(data), data_only=True)\n"
      "    except Exception:\n"
      "        return\n"
      "    for name in wb_f.sheetnames:\n"
      "        ws_f, ws_v = wb_f[name], wb_v[name]\n"
      "        uncached = 0\n"
      "        headers = {}\n"
      "        for r_idx, (rf, rv) in enumerate(zip(ws_f.iter_rows(max_row=250, values_only=True), ws_v.iter_rows(max_row=250, values_only=True)), 1):\n"
      "            if r_idx <= 3:\n"
      "                for c_idx, v in enumerate(rv):\n"
      "                    if isinstance(v, str) and v.strip():\n"
      "                        headers[c_idx] = v.strip()[:40]\n"
      "            for c_idx, (cf, cv) in enumerate(zip(rf, rv)):\n"
      "                if isinstance(cf, str) and cf.startswith('=') and cv is None:\n"
      "                    uncached += 1\n"
      "                if isinstance(cv, str) and ph_re.search(cv):\n"
      "                    findings.append(f'[PLACEHOLDER] {label}:{name}!R{r_idx}C{c_idx+1}={cv[:40]!r}')\n"
      "                elif isinstance(cv, (int, float)) and cv < 0 and c_idx in headers and neg_hdr_re.search(headers[c_idx]):\n"
      "                    findings.append(f'[NEG_VALUE] {label}:{name}!R{r_idx} ({headers[c_idx]})={cv:g}')\n"
      "                if len(findings) >= max_items * 2:\n"
      "                    break\n"
      "        if uncached > 0:\n"
      "            findings.append(f'[UNCACHED_FORMULA] {label}:{name} has {uncached} formula cell(s) with cached value None (re-evaluate or write values)')\n"
      "for root, dirs, files in os.walk('.'):\n"
      "    dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venv', '__pycache__', 'node_modules')]\n"
      "    rel_root = os.path.relpath(root, '.')\n"
      "    if 'output' not in rel_root.lower() and rel_root != '.': continue\n"
      "    for fn in sorted(files):\n"
      "        p = os.path.join(root, fn)\n"
      "        low = fn.lower()\n"
      "        if low.endswith('.zip'):\n"
      "            try:\n"
      "                with zipfile.ZipFile(p) as zf:\n"
      "                    for nm in zf.namelist():\n"
      "                        if nm.lower().endswith('.xlsx'):\n"
      "                            scan_xlsx(zf.read(nm), f'{p}!{nm}')\n"
      "            except Exception:\n"
      "                pass\n"
      "        elif low.endswith('.xlsx') and ('output' in rel_root.lower() or 'submission' in low):\n"
      "            try:\n"
      "                with open(p, 'rb') as fh: scan_xlsx(fh.read(), p)\n"
      "            except Exception:\n"
      "                pass\n"
      "        elif low.endswith('.ifc') and ('output' in rel_root.lower() or 'submission' in rel_root.lower() or 'submission' in low):\n"
      "            try:\n"
      "                import ifcopenshell, ifcopenshell.geom\n"
      "                model = ifcopenshell.open(p)\n"
      "                settings = ifcopenshell.geom.settings()\n"
      "                mep_types = ('IfcPipeSegment', 'IfcDuctSegment', 'IfcCableCarrierSegment', 'IfcFlowSegment')\n"
      "                obs_types = ('IfcBeam', 'IfcColumn', 'IfcSlab', 'IfcWall')\n"
      "                def get_boxes(types):\n"
      "                    boxes = []\n"
      "                    for tp in types:\n"
      "                        for el in model.by_type(tp)[:150]:\n"
      "                            try:\n"
      "                                shp = ifcopenshell.geom.create_shape(settings, el)\n"
      "                                vs = shp.geometry.verts\n"
      "                                xs, ys, zs = vs[0::3], vs[1::3], vs[2::3]\n"
      "                                if xs:\n"
      "                                    boxes.append((el.is_a() + '#' + str(el.id()), min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)))\n"
      "                            except Exception:\n"
      "                                pass\n"
      "                    return boxes\n"
      "                mep_b = get_boxes(mep_types)\n"
      "                obs_b = get_boxes(obs_types)\n"
      "                tol = 0.005\n"
      "                clashes = 0\n"
      "                for m in mep_b:\n"
      "                    for o in obs_b:\n"
      "                        if (m[1]+tol < o[4] and m[4]-tol > o[1] and m[2]+tol < o[5] and m[5]-tol > o[2] and m[3]+tol < o[6] and m[6]-tol > o[3]):\n"
      "                            clashes += 1\n"
      "                            if clashes <= 8:\n"
      "                                cx, cy, cz = (max(m[1],o[1])+min(m[4],o[4]))/2, (max(m[2],o[2])+min(m[5],o[5]))/2, (max(m[3],o[3])+min(m[6],o[6]))/2\n"
      "                                findings.append(f'[IFC_CLASH] {p}: {m[0]} clashes with {o[0]} near ({cx:.2f}, {cy:.2f}, {cz:.2f})')\n"
      "                if clashes > 8:\n"
      "                    findings.append(f'[IFC_CLASH] {p}: {clashes} total MEP-vs-structure AABB clashes detected')\n"
      "            except Exception:\n"
      "                pass\n"
      "if findings:\n"
      "    print('PROXY_DISAGREEMENTS (' + str(len(findings)) + '):\\n' + '\\n'.join(findings[:max_items]))\n"
      "else:\n"
      "    print('PROXY_DISAGREEMENTS: none')\n"
  )
  b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
  return f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\""


class DocumentCoverageTracker:
  """Tracks which [HIGH]-priority governing documents were actually read.

  Closes the recall gap observed on 65-89 file engineering packages by
  comparing the 0-token corpus index's [HIGH] governing docs against files
  actually accessed via read_file/view_image/bash, and surfacing unread
  governing docs before finalization.
  """

  def __init__(self, *, enabled: bool = True) -> None:
    self.enabled = enabled
    self.high_docs: list[str] = []
    self.accessed: set[str] = set()

  def load_from_digest(self, corpus_digest: str) -> int:
    """Extracts [HIGH] document paths from the 0-token corpus index output."""
    if not self.enabled or not corpus_digest:
      return 0
    seen = set(self.high_docs)
    for line in corpus_digest.splitlines():
      m = re.match(r"^\[HIGH\]\s+(.+?)\s+\(\d+KB\):", line.strip())
      if m:
        p = m.group(1).strip()
        if p not in seen:
          self.high_docs.append(p)
          seen.add(p)
    return len(self.high_docs)

  def record_access(self, text: str) -> None:
    """Marks any [HIGH] doc whose path or basename appears in a tool call."""
    if not self.enabled or not text or not self.high_docs:
      return
    low = text.lower()
    for p in self.high_docs:
      if p in self.accessed:
        continue
      base = os.path.basename(p).lower()
      norm = p.lstrip("./").lower()
      if (base and base in low) or (norm and norm in low):
        self.accessed.add(p)

  def unread_high_docs(self) -> list[str]:
    if not self.enabled:
      return []
    return [p for p in self.high_docs if p not in self.accessed]

  def coverage_ratio(self) -> float:
    if not self.high_docs:
      return 1.0
    return len(self.accessed) / len(self.high_docs)

  def format_unread_report(self, max_items: int = 12) -> str:
    unread = self.unread_high_docs()
    if not self.enabled or not unread:
      return ""
    lines = [
        f"High-Priority Document Coverage Audit ({len(self.accessed)}/{len(self.high_docs)} read; "
        f"{len(unread)} UNREAD governing document(s)):"
    ]
    for p in unread[:max_items]:
      lines.append(f"- [UNREAD_HIGH] {p}")
    if len(unread) > max_items:
      lines.append(f"- ... and {len(unread) - max_items} more in /tmp/_ple_corpus_index.txt")
    lines.append(
        "Verify whether any unread [HIGH] addendum/submittal/survey overrides design limits or findings."
    )
    return "\n".join(lines)


def build_corpus_index_cmd(
    index_path: str = "/tmp/_ple_corpus_index.txt",
    max_digest_chars: int = 6500,
) -> str:
  """Builds a 0-token deterministic corpus indexer command for input documents.

  Scans workspace files (.pdf/.docx/.xlsx/.csv/.txt/.md/.json/.yaml), prioritizes
  hidden governing documents (addenda, submittals, emails, geotech/surveys,
  memos, criteria), writes a full index to /tmp/_ple_corpus_index.txt, and
  prints a compact prioritized digest for Planner/Worker injection.
  """
  py_code = (
      "import os, re, sys, zipfile, xml.etree.ElementTree as ET\n"
      f"idx_path = {index_path!r}\n"
      f"max_chars = {int(max_digest_chars)}\n"
      "hi_re = re.compile(r'addend|rev|submittal|rfi|email|corresp|memo|criteria|spec|basis|geotech|soil|survey|tree|wage|schedule|weather|code|owner|amend|override|errata|note', re.I)\n"
      "sig_re = re.compile(r'rev\\b|addend|submittal|shall|must|limit|max|min|cap\\b|budget|allowable|soil|water|wet.?bulb|wind|seismic|pickup|clearance|embed|tree|wage|override|supersed|govern|psf|plf|psi|gpm|kv|amp|usd|\\$', re.I)\n"
      "exts = {'.txt', '.md', '.csv', '.json', '.yaml', '.yml', '.docx', '.xlsx', '.pdf'}\n"
      "try:\n"
      "    import openpyxl\n"
      "except Exception:\n"
      "    openpyxl = None\n"
      "pdf_mod = None\n"
      "for mod in ('pypdf', 'PyPDF2', 'fitz'):\n"
      "    try:\n"
      "        pdf_mod = __import__(mod)\n"
      "        break\n"
      "    except Exception:\n"
      "        pass\n"
      "files = []\n"
      "for root, dirs, fns in os.walk('.'):\n"
      "    depth = root.count(os.sep)\n"
      "    dirs[:] = [d for d in sorted(dirs) if not d.startswith('.') and d.lower() not in ('output', 'submission', 'venv', '__pycache__', 'node_modules') and depth < 5]\n"
      "    for fn in sorted(fns):\n"
      "        ext = os.path.splitext(fn)[1].lower()\n"
      "        if ext in exts:\n"
      "            p = os.path.join(root, fn)\n"
      "            prio = 0 if hi_re.search(p) else 1\n"
      "            files.append((prio, p, ext))\n"
      "files.sort(key=lambda x: (x[0], x[1]))\n"
      "def extract_lines(p, ext):\n"
      "    lines = []\n"
      "    try:\n"
      "        if ext in ('.txt', '.md', '.csv', '.json', '.yaml', '.yml'):\n"
      "            with open(p, 'r', encoding='utf-8', errors='replace') as fh:\n"
      "                raw = fh.read(24000).splitlines()\n"
      "            lines = [l.strip() for l in raw if l.strip()]\n"
      "        elif ext == '.docx':\n"
      "            with zipfile.ZipFile(p) as zf:\n"
      "                root = ET.fromstring(zf.read('word/document.xml'))\n"
      "                ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}\n"
      "                for para in root.findall('.//w:p', ns):\n"
      "                    t = ''.join(x.text or '' for x in para.findall('.//w:t', ns)).strip()\n"
      "                    if t: lines.append(t)\n"
      "                    if len(lines) >= 80: break\n"
      "        elif ext == '.xlsx' and openpyxl is not None:\n"
      "            wb = openpyxl.load_workbook(p, read_only=True, data_only=True)\n"
      "            lines.append('Sheets: ' + ', '.join(wb.sheetnames[:12]))\n"
      "            for ws in wb.worksheets[:4]:\n"
      "                for row in ws.iter_rows(max_row=3, max_col=12, values_only=True):\n"
      "                    vals = [str(v).strip() for v in row if v is not None and str(v).strip()]\n"
      "                    if vals: lines.append(f'[{ws.title}] ' + ' | '.join(vals[:8]))\n"
      "            wb.close()\n"
      "        elif ext == '.pdf' and pdf_mod is not None:\n"
      "            if pdf_mod.__name__ == 'fitz':\n"
      "                doc = pdf_mod.open(p)\n"
      "                for pg in doc[:3]:\n"
      "                    lines.extend(l.strip() for l in pg.get_text().splitlines() if l.strip())\n"
      "                doc.close()\n"
      "            else:\n"
      "                rdr = pdf_mod.PdfReader(p)\n"
      "                for pg in rdr.pages[:3]:\n"
      "                    lines.extend(l.strip() for l in (pg.extract_text() or '').splitlines() if l.strip())\n"
      "    except Exception as e:\n"
      "        return [f'(parse skipped: {type(e).__name__})']\n"
      "    out = []\n"
      "    if lines:\n"
      "        out.append(lines[0][:160])\n"
      "    for l in lines[1:]:\n"
      "        if sig_re.search(l):\n"
      "            out.append(l[:180])\n"
      "            if len(out) >= 3: break\n"
      "    return out\n"
      "entries = []\n"
      "for prio, p, ext in files[:120]:\n"
      "    tag = 'HIGH' if prio == 0 else 'DOC'\n"
      "    sz = os.path.getsize(p) // 1024\n"
      "    snips = extract_lines(p, ext)\n"
      "    body = ' ; '.join(snips) if snips else '(no text preview)'\n"
      "    entries.append(f'[{tag}] {p} ({sz}KB): {body}')\n"
      "full = f'Indexed {len(entries)}/{len(files)} input document(s):\\n' + '\\n'.join(entries)\n"
      "try:\n"
      "    with open(idx_path, 'w', encoding='utf-8') as fh:\n"
      "        fh.write(full)\n"
      "except Exception:\n"
      "    pass\n"
      "if len(full) > max_chars:\n"
      "    print(full[:max_chars] + f'\\n[... truncated; full index saved at {idx_path} ...]')\n"
      "else:\n"
      "    print(full)\n"
  )
  b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
  return f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\""


class SequentialStagnationDetector:
  """P03 v2.0 Shiryaev-Roberts e-detector for online stagnation/loop detection.

  Maintains a sequential SR statistic R_t = (1 + R_{t-1}) * e_t over tool
  outcomes (repeated signatures, tool errors, constraint violations vs
  productive progress). When R_t >= threshold, fires a change-point alarm and
  resets R_t to prevent multi-turn dead-end loops.
  """

  def __init__(self, *, enabled: bool = True, threshold: float = 18.0) -> None:
    self.enabled = enabled
    self.threshold = max(2.0, float(threshold))
    self.sr_stat = 0.0
    self.alarms = 0
    self._recent_sigs: list[str] = []

  def observe(
      self,
      signature: str,
      *,
      is_error: bool = False,
      is_progress: bool = False,
  ) -> tuple[bool, str]:
    """Updates SR statistic and returns (alarm_triggered, diagnostic_note)."""
    if not self.enabled:
      return False, ""
    sig = (signature or "").strip()[:120]
    repeated = bool(sig and sig in self._recent_sigs[-4:])
    if sig:
      self._recent_sigs.append(sig)
      if len(self._recent_sigs) > 12:
        self._recent_sigs.pop(0)

    if is_progress and not is_error and not repeated:
      e_val = 0.40
    elif is_error and repeated:
      e_val = 2.60
    elif repeated:
      e_val = 2.10
    elif is_error:
      e_val = 1.80
    else:
      e_val = 0.70

    self.sr_stat = min(1e6, (1.0 + self.sr_stat) * e_val)
    if self.sr_stat >= self.threshold:
      peak = self.sr_stat
      self.sr_stat = 0.0
      self.alarms += 1
      return (
          True,
          f"SR stagnation alarm #{self.alarms} (R={peak:.1f}>={self.threshold:.1f}, "
          f"repeated={repeated}, error={is_error})",
      )
    return False, ""


def build_proxy_disagreement_cmd(max_items: int = 15) -> str:
  """P11 proxy disagreement-triggered audit command (0-token).

  Scans deliverable .xlsx (including inside .zip) and .csv/.json outputs for
  high-risk proxy anomalies (uncached formula None values, placeholder tokens,
  negative margins/capacities) and prints a prioritized Top-K disagreement list
  for the bounded LLM Verifier to inspect directly.
  """
  py_code = (
      "import io, os, re, zipfile\n"
      f"max_items = {int(max_items)}\n"
      "ph_re = re.compile(r'\\b(TBD|TODO|PLACEHOLDER|INSERT|XXX)\\b', re.I)\n"
      "neg_hdr_re = re.compile(r'margin|capacity|clearance|allowable|cost|qty|quantity|count|ratio|safety', re.I)\n"
      "findings = []\n"
      "try:\n"
      "    import openpyxl\n"
      "except Exception:\n"
      "    openpyxl = None\n"
      "def scan_xlsx(data, label):\n"
      "    if openpyxl is None: return\n"
      "    try:\n"
      "        wb_f = openpyxl.load_workbook(io.BytesIO(data), data_only=False)\n"
      "        wb_v = openpyxl.load_workbook(io.BytesIO(data), data_only=True)\n"
      "    except Exception:\n"
      "        return\n"
      "    for name in wb_f.sheetnames:\n"
      "        ws_f, ws_v = wb_f[name], wb_v[name]\n"
      "        uncached = 0\n"
      "        headers = {}\n"
      "        for r_idx, (rf, rv) in enumerate(zip(ws_f.iter_rows(max_row=250, values_only=True), ws_v.iter_rows(max_row=250, values_only=True)), 1):\n"
      "            if r_idx <= 3:\n"
      "                for c_idx, v in enumerate(rv):\n"
      "                    if isinstance(v, str) and v.strip():\n"
      "                        headers[c_idx] = v.strip()[:40]\n"
      "            for c_idx, (cf, cv) in enumerate(zip(rf, rv)):\n"
      "                if isinstance(cf, str) and cf.startswith('=') and cv is None:\n"
      "                    uncached += 1\n"
      "                if isinstance(cv, str) and ph_re.search(cv):\n"
      "                    findings.append(f'[PLACEHOLDER] {label}:{name}!R{r_idx}C{c_idx+1}={cv[:40]!r}')\n"
      "                elif isinstance(cv, (int, float)) and cv < 0 and c_idx in headers and neg_hdr_re.search(headers[c_idx]):\n"
      "                    findings.append(f'[NEG_VALUE] {label}:{name}!R{r_idx} ({headers[c_idx]})={cv:g}')\n"
      "                if len(findings) >= max_items * 2:\n"
      "                    break\n"
      "        if uncached > 0:\n"
      "            findings.append(f'[UNCACHED_FORMULA] {label}:{name} has {uncached} formula cell(s) with cached value None (re-evaluate or write values)')\n"
      "for root, dirs, files in os.walk('.'):\n"
      "    dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venv', '__pycache__', 'node_modules')]\n"
      "    rel_root = os.path.relpath(root, '.')\n"
      "    if 'output' not in rel_root.lower() and rel_root != '.': continue\n"
      "    for fn in sorted(files):\n"
      "        p = os.path.join(root, fn)\n"
      "        low = fn.lower()\n"
      "        if low.endswith('.zip'):\n"
      "            try:\n"
      "                with zipfile.ZipFile(p) as zf:\n"
      "                    for nm in zf.namelist():\n"
      "                        if nm.lower().endswith('.xlsx'):\n"
      "                            scan_xlsx(zf.read(nm), f'{p}!{nm}')\n"
      "            except Exception:\n"
      "                pass\n"
      "        elif low.endswith('.xlsx') and ('output' in rel_root.lower() or 'submission' in low):\n"
      "            try:\n"
      "                with open(p, 'rb') as fh: scan_xlsx(fh.read(), p)\n"
      "            except Exception:\n"
      "                pass\n"
      "        elif low.endswith('.ifc') and ('output' in rel_root.lower() or 'submission' in rel_root.lower() or 'submission' in low):\n"
      "            try:\n"
      "                import ifcopenshell, ifcopenshell.geom\n"
      "                model = ifcopenshell.open(p)\n"
      "                settings = ifcopenshell.geom.settings()\n"
      "                mep_types = ('IfcPipeSegment', 'IfcDuctSegment', 'IfcCableCarrierSegment', 'IfcFlowSegment')\n"
      "                obs_types = ('IfcBeam', 'IfcColumn', 'IfcSlab', 'IfcWall')\n"
      "                def get_boxes(types):\n"
      "                    boxes = []\n"
      "                    for tp in types:\n"
      "                        for el in model.by_type(tp)[:150]:\n"
      "                            try:\n"
      "                                shp = ifcopenshell.geom.create_shape(settings, el)\n"
      "                                vs = shp.geometry.verts\n"
      "                                xs, ys, zs = vs[0::3], vs[1::3], vs[2::3]\n"
      "                                if xs:\n"
      "                                    boxes.append((el.is_a() + '#' + str(el.id()), min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)))\n"
      "                            except Exception:\n"
      "                                pass\n"
      "                    return boxes\n"
      "                mep_b = get_boxes(mep_types)\n"
      "                obs_b = get_boxes(obs_types)\n"
      "                tol = 0.005\n"
      "                clashes = 0\n"
      "                for m in mep_b:\n"
      "                    for o in obs_b:\n"
      "                        if (m[1]+tol < o[4] and m[4]-tol > o[1] and m[2]+tol < o[5] and m[5]-tol > o[2] and m[3]+tol < o[6] and m[6]-tol > o[3]):\n"
      "                            clashes += 1\n"
      "                            if clashes <= 8:\n"
      "                                cx, cy, cz = (max(m[1],o[1])+min(m[4],o[4]))/2, (max(m[2],o[2])+min(m[5],o[5]))/2, (max(m[3],o[3])+min(m[6],o[6]))/2\n"
      "                                findings.append(f'[IFC_CLASH] {p}: {m[0]} clashes with {o[0]} near ({cx:.2f}, {cy:.2f}, {cz:.2f})')\n"
      "                if clashes > 8:\n"
      "                    findings.append(f'[IFC_CLASH] {p}: {clashes} total MEP-vs-structure AABB clashes detected')\n"
      "            except Exception:\n"
      "                pass\n"
      "if findings:\n"
      "    print('PROXY_DISAGREEMENTS (' + str(len(findings)) + '):\\n' + '\\n'.join(findings[:max_items]))\n"
      "else:\n"
      "    print('PROXY_DISAGREEMENTS: none')\n"
  )
  b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
  return f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\""


class DocumentCoverageTracker:
  """Tracks which [HIGH]-priority governing documents were actually read.

  Closes the recall gap observed on 65-89 file engineering packages by
  comparing the 0-token corpus index's [HIGH] governing docs against files
  actually accessed via read_file/view_image/bash, and surfacing unread
  governing docs before finalization.
  """

  def __init__(self, *, enabled: bool = True) -> None:
    self.enabled = enabled
    self.high_docs: list[str] = []
    self.accessed: set[str] = set()

  def load_from_digest(self, corpus_digest: str) -> int:
    """Extracts [HIGH] document paths from the 0-token corpus index output."""
    if not self.enabled or not corpus_digest:
      return 0
    seen = set(self.high_docs)
    for line in corpus_digest.splitlines():
      m = re.match(r"^\[HIGH\]\s+(.+?)\s+\(\d+KB\):", line.strip())
      if m:
        p = m.group(1).strip()
        if p not in seen:
          self.high_docs.append(p)
          seen.add(p)
    return len(self.high_docs)

  def record_access(self, text: str) -> None:
    """Marks any [HIGH] doc whose path or basename appears in a tool call."""
    if not self.enabled or not text or not self.high_docs:
      return
    low = text.lower()
    for p in self.high_docs:
      if p in self.accessed:
        continue
      base = os.path.basename(p).lower()
      norm = p.lstrip("./").lower()
      if (base and base in low) or (norm and norm in low):
        self.accessed.add(p)

  def unread_high_docs(self) -> list[str]:
    if not self.enabled:
      return []
    return [p for p in self.high_docs if p not in self.accessed]

  def coverage_ratio(self) -> float:
    if not self.high_docs:
      return 1.0
    return len(self.accessed) / len(self.high_docs)

  def format_unread_report(self, max_items: int = 12) -> str:
    unread = self.unread_high_docs()
    if not self.enabled or not unread:
      return ""
    lines = [
        f"High-Priority Document Coverage Audit ({len(self.accessed)}/{len(self.high_docs)} read; "
        f"{len(unread)} UNREAD governing document(s)):"
    ]
    for p in unread[:max_items]:
      lines.append(f"- [UNREAD_HIGH] {p}")
    if len(unread) > max_items:
      lines.append(f"- ... and {len(unread) - max_items} more in /tmp/_ple_corpus_index.txt")
    lines.append(
        "Verify whether any unread [HIGH] addendum/submittal/survey overrides design limits or findings."
    )
    return "\n".join(lines)

