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
    self.verify_calls = 0
    self.fix_rounds = 0

  def add_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
    """Accumulates token usage across all roles in a task."""
    self.input_tokens_used += max(0, prompt_tokens)
    self.output_tokens_used += max(0, completion_tokens)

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
    if self.token_budget_exhausted(0.80):
      return VerificationDecision(
          should_verify=False,
          should_fix=False,
          reason=(
              f"token_fix_cap(in={self.input_tokens_used},"
              f"out={self.output_tokens_used})"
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
          "amp",
          "cable",
          "breaker",
          "panel",
          "transformer",
          "switchgear",
          "nec",
          "load calc",
          "short-circuit",
          "grounding",
          "energization",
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
          "eor",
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

