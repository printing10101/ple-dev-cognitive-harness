# Copyright 2026 Google LLC (derived from PLE plan-verify starter)
# Licensed under the Apache License, Version 2.0.

"""Plan-work-verify harness augmented with developmental cognitive-economics
controls (BudgetGate, SlotMemoryManager, DomainPolarizer), deterministic
execution pre-check, and task MCP server integration.
"""

import asyncio
import base64
import hashlib
import json
import os
import re
from typing import Any

import harness
import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
SEND_EFFORT = not MODEL.lower().startswith("openai-compatible/") and (
    bool(os.environ.get("REASONING_EFFORT"))
    or any(
        m in MODEL.lower()
        for m in ("claude", "gemini", "gpt", "glm", "deepseek")
    )
)
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 10_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)|out of memory",
    re.I,
)
CUT_KEEP = 800
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "12000"))
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "32000"))
MAX_ACTIVE_IMAGES = 3
CACHE_MARK = "claude" in MODEL.lower()
PLAN_SHARE = 0.1
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 3
DIRECT_MCP_CHARS = 12_000
MAX_TOOLS = 64

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = (
    "You plan an engineering task that another engineer will carry out in a"
    " Linux container with no internet access. Inspect the task instructions,"
    " the 0-token Deterministic Document Index, and key [HIGH] governing files"
    " with your tools (bash starts in {workdir}, max 8 tool-calling turns; use"
    " view_image to inspect PNG/JPG drawings), and NEVER create/change files or"
    " claim the task is complete.{mcp_note} Use pin_fact(key, value) to save"
    " verified governing clauses, addenda/submittal overrides, deliverable"
    " paths, and numeric limits so they survive compaction. Output a concise"
    " plan: (1) exact deliverable paths, archive members, sheets/columns/layers,"
    " and required Register/Findings rows; (2) ALL [HIGH] governing documents"
    " (criteria, addenda, submittals, RFIs/emails, geotech/surveys, catalogues)"
    " that must be parsed for complete recall; (3) two-stage Feasibility-First"
    " solver plan: Stage A locks 100% hard-constraint compliance across ALL"
    " items x ALL scenarios, then Stage B optimizes cost/objective strictly"
    " within that verified feasible set."
)

WORKER = (
    "You are an expert engineer working on a task in a Linux container with no"
    " internet access. Your tools act inside it, and bash starts in {workdir}."
    "{mcp_note} A plan for the task follows; use it, and correct it where the"
    " files show it is wrong. Use view_image to read engineering drawings"
    " (.png/.jpg) and visually verify rendered layouts, and use Python to"
    " parse .docx/.pdf/.csv/.xlsx/.ifc inputs—NEVER invent or leave"
    " placeholder numbers. IMPORTANT: Read ALL [HIGH] governing documents"
    " listed in the Deterministic Document Index (addenda, submittals, emails,"
    " surveys, catalogues, criteria) so zero hidden overrides, findings, or"
    " register clauses are missed, and call pin_fact(key, value) on verified"
    " parameters. TWO-STAGE FEASIBILITY-FIRST SOLVING (CRITICAL): Breaking even"
    " ONE hard safety/feasibility constraint on ANY single item destroys design"
    " validity, so NEVER trade hard compliance for marginal cost savings."
    " Stage A — Full-Matrix Feasibility & Recall: enumerate EVERY governing"
    " hard constraint across ALL items x ALL load cases/scenarios (every zone,"
    " pier, chord, pull, feeder, or equipment unit—never check only one worst"
    " case), leave a prudent safety margin away from limits/forbidden bands,"
    " and file all verified governing requirements completely in any required"
    " Register/Findings deliverable. Stage B — Constrained Optimization:"
    " optimize cost/efficiency strictly among candidates that pass 100% of"
    " Stage A hard checks in Python. Call assert_constraint(constraint, value,"
    " limit, op, unit, source) for governing hard limits. Build early: write"
    " and run a builder script to produce a complete draft deliverable on disk"
    " within your first ~25 tool calls. Before finishing, write a full-matrix"
    " verification script to /tmp/_ple_verify_constraints.py (outside {workdir})"
    " that reloads your final deliverables from disk and loops over EVERY item/"
    "row to assert all hard margins >= 0, zero Excel formula/cached-None errors,"
    " and cross-file numerical agreement, and confirm it exits 0. If a"
    " deliverable is a Python script (e.g. solution.py), test running it from"
    " /tmp (cd /tmp && python3 <script>) so it exits 0 cleanly. When done,"
    " reply without calling a tool: a short summary of each deliverable, where"
    " it is, and the verified key numbers."
)

VERIFIER = (
    "You check an engineer's work on a task in a Linux container. You get the"
    " task, the plan, pinned engineering facts, and the engineer's summary."
    " Use bash/python (and view_image for drawings/renders) to actually"
    " inspect every deliverable (extract/list .zip contents, verify .xlsx"
    " cells have computed numeric values with no #REF!/#NAME?/None errors,"
    " check .dxf layers/entities, verify EVERY hard constraint margin is >= 0"
    " with no negative margins or flipped percentiles, cross-check numbers"
    " across all files and source docs, and run any .py scripts from /tmp)."
    " Reject any placeholder, negative-margin, or inconsistent values. Do not"
    " create or change any file. If everything holds, reply with the single"
    " word PASS and nothing else. Otherwise reply with a numbered list of"
    " specific gaps."
)


def tool(name, description, required=None, **params):
  """Builds an OpenAI function-tool definition dictionary."""
  req = list(params) if required is None else required
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {
                  k: (v if isinstance(v, dict) else {"type": v})
                  for k, v in params.items()
              },
              "required": req,
          },
      },
  }


BASE_TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "view_image",
        "Inspect a PNG/JPG/WEBP image file (e.g. engineering drawing or rendered plot).",
        path="string",
    ),
    tool(
        "pin_fact",
        "Pin a verified engineering parameter, clause, or numeric constraint into persistent slot memory so it survives context compaction.",
        key="string",
        value="string",
    ),
    tool(
        "assert_constraint",
        "Deterministically evaluate and record a hard engineering constraint (e.g. capacity >= demand, DCR <= 1.0, clearance >= min). Returns exact signed margin and PASS/VIOLATION; any active VIOLATION blocks finalization.",
        ["constraint", "value", "limit", "op"],
        constraint="string",
        value="number",
        limit="number",
        op={"type": "string", "enum": [">=", "<=", ">", "<", "==", "!="]},
        unit="string",
        source="string",
    ),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]
MCP_META_TOOLS = [
    tool(
        "mcp_find",
        "Find task MCP tools matching a query and show their parameter schemas.",
        ["query"],
        query={"type": "string", "description": "Tool name or keywords."},
    ),
    tool(
        "mcp_call",
        "Invoke a task MCP tool by name.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "Exact MCP tool name."},
        arguments={"type": "object", "description": "JSON arguments."},
    ),
]


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="dev-cognitive-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind in ("resource", "resource_link"):
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class MCPRegistry:
  """Discovers and routes MCP server tools for a task session."""

  def __init__(self, session: taskbridge.Session) -> None:
    self.session = session
    self.tools_map: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.extra_functions: list[dict[str, Any]] = []
    self.prompt_note: str = ""

  async def connect(self) -> None:
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        raw_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        name = raw_name
        idx = 2
        while name in self.tools_map:
          name = f"{raw_name}_{idx}"
          idx += 1
        self.tools_map[name] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.tools_map:
      return
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.tools_map.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(BASE_TOOLS) + len(functions) <= MAX_TOOLS
    ):
      self.extra_functions = functions
      self.prompt_note = (
          " Task-specific MCP tools are also available in your tool list."
      )
    else:
      self.extra_functions = list(MCP_META_TOOLS)
      names = ", ".join(self.tools_map.keys())
      self.prompt_note = (
          " Task-specific MCP tools are available via mcp_find/mcp_call: "
          f"{names[:2000]}"
      )

  def find(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.tools_map.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return f"no MCP tool matches {query!r}"
    return "\n\n".join(
        f"{name}: {(t.get('description') or '')[:400]}\nparameters: "
        f"{json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    )


def clip(text):
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024


async def run_tool(
    session,
    fn,
    memory: harness.SlotMemoryManager,
    mcp: MCPRegistry,
    pending_images: list[tuple[str, str]] | None = None,
    constraint_gate: harness.ConstraintFeasibilityGate | None = None,
):
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "mcp_find":
      return clip(mcp.find(str(args.get("query", ""))))
    if name == "mcp_call":
      target_name = str(args.get("tool", ""))
      raw_args = args.get("arguments") or {}
      if isinstance(raw_args, str):
        raw_args = json.loads(raw_args)
      if target_name not in mcp.tools_map:
        return f"error: no MCP tool named {target_name!r}; use mcp_find"
      server, t = mcp.tools_map[target_name]
      return clip(await server.call(t["name"], raw_args))
    if name in mcp.tools_map:
      server, t = mcp.tools_map[name]
      return clip(await server.call(t["name"], args))
    if name == "bash":
      result = await session.exec(args["command"])
      out = clip(f"exit code {result['exit_code']}\n{result['output']}")
      if result["exit_code"] != 0:
        memory.record(
            f"bash_err_{memory.step}",
            f"cmd `{args['command'][:80]}` -> exit {result['exit_code']}: {result['output'][:200]}",
            kind="diagnostic",
        )
      return out
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "view_image":
      img_path = args["path"]
      ext = os.path.splitext(img_path)[1].lower()
      mime = _IMAGE_MIMES.get(ext)
      if not mime:
        return f"error: unsupported image extension {ext!r}; use .png/.jpg/.webp"
      raw = await session.read_file(img_path)
      if len(raw) > MAX_IMAGE_BYTES:
        return (
            f"error: image {img_path} is {len(raw)} bytes (> {MAX_IMAGE_BYTES});"
            " crop or downscale it first with Python/PIL"
        )
      b64 = base64.b64encode(raw).decode("ascii")
      if pending_images is not None:
        pending_images.append((img_path, f"data:{mime};base64,{b64}"))
      memory.record(
          f"img:{img_path}",
          f"Inspected image {img_path} ({len(raw) // 1024} KB)",
          kind="anchor",
      )
      return f"Loaded image {img_path} ({len(raw) // 1024} KB); attached below."
    if name == "pin_fact":
      return memory.pin_fact(str(args["key"]), str(args["value"]))
    if name == "assert_constraint":
      if constraint_gate is None:
        return "error: constraint gate unavailable"
      c_name = str(args.get("constraint") or args.get("name") or "")
      passed, msg = constraint_gate.assert_constraint(
          c_name,
          float(args["value"]),
          float(args["limit"]),
          str(args["op"]),
          unit=str(args.get("unit", "")),
          source=str(args.get("source", "")),
      )
      memory.record(
          f"cst:{c_name}",
          msg,
          kind="anchor" if passed else "diagnostic",
          pinned=passed,
      )
      return msg
    if name == "write_file":
      written = await session.write_file(args["path"], args["content"])
      memory.on_changepoint(reason=f"rewrote {args['path']}")
      memory.record(
          f"file:{args['path']}",
          f"Wrote {written} bytes to {args['path']}",
          kind="anchor",
          pinned=True,
      )
      return f"wrote {written} bytes to {args['path']}"
    return f"error: there is no tool named {name}"
  except (taskbridge.TaskError, KeyError, ValueError, TypeError) as exc:
    memory.record(
        f"tool_err_{memory.step}",
        f"{name} failed: {exc}",
        kind="diagnostic",
    )
    return f"error: {type(exc).__name__}: {exc}"


async def shorten(session, messages):
  changed = False
  for n, m in enumerate(messages[:-4]):
    if m.get("role") == "user" and isinstance(m.get("content"), list):
      if any(b.get("type") == "image_url" for b in m["content"] if isinstance(b, dict)):
        text_parts = [
            b.get("text", "")
            for b in m["content"]
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        messages[n] = {
            "role": "user",
            "content": " ".join(text_parts) + " [earlier image evicted]",
        }
        changed = True
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return changed
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def compact_history(
    session, messages: list[dict[str, Any]], memory: harness.SlotMemoryManager
) -> bool:
  """Compacts older middle turns into SlotMemoryManager summary (P06 apoptosis)."""
  if len(messages) <= 12:
    return False
  # Find a safe cut boundary near the last 10 messages that does not orphan tool replies.
  keep_start = max(2, len(messages) - 10)
  while keep_start > 2 and messages[keep_start].get("role") == "tool":
    keep_start -= 1
  if keep_start <= 2:
    return False
  removed = keep_start - 2
  mem_text = memory.format_context()
  bridge = (
      f"[Context compacted: {removed} earlier turns evicted to stay within "
      "token budget.]"
  )
  if mem_text:
    bridge += f"\n{mem_text}"
  messages[2:keep_start] = [{"role": "user", "content": bridge}]
  await session.log(f"compacted {removed} older turns into slot memory summary")
  return True


async def recover(
    session, messages, exc, waits, until, memory: harness.SlotMemoryManager
):
  status = getattr(exc, "status_code", None)
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    if await shorten(session, messages):
      return True
    return await compact_history(session, messages, memory)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


def conversation(system, session, prompt, mcp_note=""):
  return [
      {
          "role": "system",
          "content": system.format(workdir=session.workdir, mcp_note=mcp_note),
      },
      {"role": "user", "content": prompt},
  ]


def aggregate_stream_chunks(chunks: list[Any]) -> tuple[dict[str, Any], str | None, Any]:
  """Aggregates OpenAI Chat Completions stream chunks into (turn_dict, finish_reason, usage)."""
  content_parts: list[str] = []
  tc_map: dict[int, dict[str, Any]] = {}
  finish_reason: str | None = None
  usage = None
  for chunk in chunks:
    if getattr(chunk, "usage", None) is not None:
      usage = chunk.usage
    choices = getattr(chunk, "choices", None) or []
    if not choices:
      continue
    ch = choices[0]
    if getattr(ch, "finish_reason", None):
      finish_reason = ch.finish_reason
    delta = getattr(ch, "delta", None)
    if delta is None:
      continue
    if getattr(delta, "content", None):
      content_parts.append(delta.content)
    for tc in getattr(delta, "tool_calls", None) or []:
      idx = getattr(tc, "index", 0) or 0
      entry = tc_map.setdefault(
          idx,
          {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
      )
      if getattr(tc, "id", None):
        entry["id"] = tc.id
      fn = getattr(tc, "function", None)
      if fn is not None:
        if getattr(fn, "name", None):
          entry["function"]["name"] += fn.name
        if getattr(fn, "arguments", None):
          entry["function"]["arguments"] += fn.arguments
  turn: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
  if tc_map:
    turn["tool_calls"] = [tc_map[k] for k in sorted(tc_map)]
  return turn, finish_reason, usage


async def call_model_streaming(kwargs: dict[str, Any], timeout: float | None):
  """Calls chat.completions with streaming keepalive to avoid 30-min idle drops."""
  async def _collect(use_stream_opts: bool = True):
    stream_kwargs = {**kwargs, "stream": True}
    if use_stream_opts:
      stream_kwargs["stream_options"] = {"include_usage": True}
    chunks = []
    try:
      stream = await client.chat.completions.create(**stream_kwargs)
    except openai.BadRequestError as exc:
      if use_stream_opts and "stream_options" in str(exc).lower():
        return await _collect(use_stream_opts=False)
      raise
    async for chunk in stream:
      chunks.append(chunk)
    return aggregate_stream_chunks(chunks)

  return await asyncio.wait_for(_collect(True), timeout)


async def agent(
    session,
    messages,
    tools,
    until,
    memory: harness.SlotMemoryManager,
    mcp: MCPRegistry,
    gate: harness.BudgetGate | None = None,
    final: bool = False,
    max_turns: int | None = None,
    constraint_gate: harness.ConstraintFeasibilityGate | None = None,
    stagnation: harness.SequentialStagnationDetector | None = None,
    coverage: harness.DocumentCoverageTracker | None = None,
):
  nudges, head, waits, turn_idx = 0, "", iter(RETRY_WAITS), 0
  warned_budget = False
  warned_early = False
  while True:
    turn_idx += 1
    left = session.time_left()
    turn_cap_hit = max_turns is not None and turn_idx >= max_turns
    token_cap_hit = gate is not None and (
        gate.token_budget_exhausted(0.95)
        or not gate.shadow_reserve_ok(reserve_turns=3)
    )
    wrap_up = turn_cap_hit or token_cap_hit or (left is not None and left < until)
    if (
        not wrap_up
        and not warned_early
        and max_turns is not None
        and max_turns >= 80
        and turn_idx == 30
    ):
      warned_early = True
      messages.append({
          "role": "user",
          "content": (
              "Pacing check (turn 30): ensure you have written and executed a"
              " builder script that produces the draft deliverable on disk now,"
              " then use remaining turns to verify and refine numbers."
          ),
      })
    if (
        not wrap_up
        and not warned_budget
        and max_turns is not None
        and max_turns >= 20
        and turn_idx >= max_turns - 10
    ):
      warned_budget = True
      messages.append({
          "role": "user",
          "content": (
              f"Budget notice: {max_turns - turn_idx} turns left before wrap-up."
              " Finalize your deliverables and run a quick check now."
          ),
      })
    if wrap_up and messages[-1:] != [WRAP_UP]:
      messages.append(dict(WRAP_UP))
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    kwargs = dict(
        model=MODEL,
        messages=marked(messages),
        tools=tools,
        tool_choice="none" if wrap_up else "auto",
        max_completion_tokens=MAX_OUTPUT_TOKENS,
    )
    if SEND_EFFORT:
      kwargs["reasoning_effort"] = EFFORT
    try:
      turn, finish_reason, usage = await call_model_streaming(kwargs, timeout)
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until, memory):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if usage:
      details = getattr(usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          usage.prompt_tokens,
          usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      if gate is not None:
        gate.add_usage(usage.prompt_tokens, usage.completion_tokens)
      if usage.prompt_tokens >= COMPACT_AT_TOKENS:
        await compact_history(session, messages, memory)
    cut = finish_reason == "length"
    msg_content = turn.get("content") or ""
    msg_tool_calls = turn.get("tool_calls") or []
    text = head + msg_content
    if final and text:
      session.final_message = text
    if wrap_up or not msg_tool_calls:
      turn.pop("tool_calls", None)
      if msg_content:
        messages.append(turn)
      if wrap_up or (msg_content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    if not turn.get("content"):
      turn.pop("content", None)
    messages.append(turn)
    pending_images: list[tuple[str, str]] = []
    stagnation_alarm_msg = ""
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      if coverage is not None and call["function"]["name"] in (
          "read_file",
          "view_image",
          "bash",
      ):
        coverage.record_access(call["function"]["arguments"])
      content = await run_tool(
          session,
          call["function"],
          memory,
          mcp,
          pending_images,
          constraint_gate=constraint_gate,
      )
      if coverage is not None and call["function"]["name"] in (
          "read_file",
          "view_image",
          "bash",
      ):
        coverage.record_access(content[:4000])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
      if stagnation is not None and not stagnation_alarm_msg:
        fn_name = call["function"]["name"]
        raw_args = call["function"]["arguments"] or ""
        arg_hash = hashlib.md5(raw_args.encode("utf-8", "ignore")).hexdigest()[:12]
        sig = f"{fn_name}:{arg_hash}"
        is_err = (
            content.startswith("error:")
            or (
                content.startswith("exit code ")
                and not content.startswith("exit code 0\n")
            )
            or "[VIOLATION]" in content
        )
        is_prog = fn_name in ("write_file", "pin_fact") or "[PASS]" in content
        alarm, alarm_msg = stagnation.observe(
            sig, is_error=is_err, is_progress=is_prog
        )
        if alarm:
          stagnation_alarm_msg = alarm_msg
    if left is not None and isinstance(messages[-1].get("content"), str):
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )
    if stagnation_alarm_msg:
      await session.log(stagnation_alarm_msg)
      memory.on_changepoint(reason="sr_stagnation_alarm")
      messages.append({
          "role": "user",
          "content": (
              f"[Stagnation Detector: {stagnation_alarm_msg}] You appear stuck"
              " in repeated reads or errors. Stop retrying the same step;"
              " inspect /tmp/_ple_corpus_index.txt if needed and pivot to"
              " writing/running a clean deterministic Python solver to generate"
              " a feasible deliverable now."
          ),
      })
    if pending_images:
      blocks: list[dict[str, Any]] = [
          {
              "type": "text",
              "text": "Attached image(s) from view_image: "
              + ", ".join(p for p, _ in pending_images),
          }
      ]
      for _, url in pending_images:
        blocks.append({"type": "image_url", "image_url": {"url": url}})
      messages.append({"role": "user", "content": blocks})
      # Image apoptosis: keep at most MAX_ACTIVE_IMAGES image messages in live context.
      img_msg_indices = [
          idx
          for idx, msg in enumerate(messages)
          if msg.get("role") == "user"
          and isinstance(msg.get("content"), list)
          and any(
              isinstance(b, dict) and b.get("type") == "image_url"
              for b in msg["content"]
          )
      ]
      for old_idx in img_msg_indices[:-MAX_ACTIVE_IMAGES]:
        text_parts = [
            b.get("text", "")
            for b in messages[old_idx]["content"]
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        messages[old_idx] = {
            "role": "user",
            "content": " ".join(text_parts) + " [older image evicted]",
        }


async def run_deterministic_precheck(
    session,
    memory: harness.SlotMemoryManager,
    constraint_gate: harness.ConstraintFeasibilityGate | None = None,
    enable_proxy_disagreement: bool = True,
    coverage: harness.DocumentCoverageTracker | None = None,
    round_idx: int = 0,
) -> tuple[bool, str, str]:
  """Runs hard-constraint gate, deliverable audit, coverage gate, proxy scan, and .py check."""
  notes: list[str] = []
  failures: list[str] = []
  proxy_report = ""

  if (
      round_idx == 0
      and coverage is not None
      and coverage.enabled
      and len(coverage.high_docs) >= 2
      and coverage.coverage_ratio() < 0.70
  ):
    failures.append(
        "Round-0 High-Priority Document Coverage Gate (<70% of [HIGH] governing"
        " docs inspected — inspect remaining addenda/submittals/surveys/criteria"
        " so zero hard constraints or findings are missed):\n"
        + coverage.format_unread_report(max_items=15)
    )

  if constraint_gate is not None and constraint_gate.enabled:
    violations = constraint_gate.violations()
    if violations:
      v_lines = [
          f"- {v.name}: {v.value:g} {v.op} {v.limit:g} (margin={v.margin:+.6g} {v.unit})".strip()
          for v in violations
      ]
      failures.append(
          "Hard-Constraint Feasibility Gate VIOLATION (re-solve inside feasible domain):\n"
          + "\n".join(v_lines)
      )
    elif constraint_gate.records:
      notes.append(
          f"Hard-Constraint Gate PASSED ({len(constraint_gate.records)} asserted constraint(s))"
      )

  audit_cmd = harness.build_deliverable_audit_cmd()
  audit_res = await session.exec(audit_cmd)
  if audit_res["exit_code"] != 0:
    failures.append(
        f"Deliverable/Constraint Script Audit FAILED (exit {audit_res['exit_code']}):\n"
        f"{audit_res['output'][-2500:]}"
    )
  else:
    notes.append("Deliverable/Constraint Script Audit PASSED")

  find_res = await session.exec(
      "find . -maxdepth 4 -path '*/output/*.py' -type f 2>/dev/null | head -n 10"
  )
  discovered = [
      os.path.normpath(os.path.join(session.workdir, line.strip()))
      for line in find_res.get("output", "").splitlines()
      if line.strip()
  ]
  slot_scripts = [
      k[5:]
      for k in memory.slots
      if k.startswith("file:")
      and k.endswith(".py")
      and ("/output/" in k or k.endswith("/solution.py"))
  ]
  resolved = []
  for p in discovered + slot_scripts:
    abs_p = p if os.path.isabs(p) else os.path.normpath(os.path.join(session.workdir, p))
    if abs_p not in resolved:
      resolved.append(abs_p)
  if resolved:
    cmd = harness.build_isolated_py_check_cmd(resolved)
    res = await session.exec(cmd)
    if res["exit_code"] != 0:
      failures.append(
          f"Isolated .py precheck FAILED (exit {res['exit_code']}):\n"
          f"{res['output'][-2500:]}"
      )
    else:
      notes.append(f"Isolated .py precheck PASSED ({len(resolved)} script(s))")

  if enable_proxy_disagreement:
    proxy_res = await session.exec(harness.build_proxy_disagreement_cmd())
    if proxy_res.get("exit_code") == 0:
      out = (proxy_res.get("output") or "").strip()
      if out and out != "PROXY_DISAGREEMENTS: none":
        proxy_report = out[:2500]
        notes.append("Proxy Disagreement Scan surfaced targeted verifier items")

  if failures:
    msg = "\n\n".join(failures)
    memory.record("precheck_fail", msg[:400], kind="diagnostic")
    return False, msg, proxy_report
  return True, "; ".join(notes) or "no deliverable checks needed", proxy_report


async def solve(session):
  """Executes planner -> worker -> precheck + gated verifier/fix loop."""
  cfg = harness.AblationConfig()
  gate = harness.BudgetGate(
      enabled=cfg.enable_budget_gate,
      min_verify_sec=MIN_STEP_SEC,
      min_fix_sec=MIN_STEP_SEC + 60,
      base_max_fix_rounds=MAX_FIX_ROUNDS,
      max_input_tokens=cfg.max_task_input_tokens,
      max_output_tokens=cfg.max_task_output_tokens,
  )
  memory = harness.SlotMemoryManager(
      enabled=cfg.enable_slot_memory,
      max_slots=cfg.max_memory_slots,
  )
  polarizer = harness.DomainPolarizer(enabled=cfg.enable_domain_polarization)
  constraint_gate = harness.ConstraintFeasibilityGate(
      enabled=cfg.enable_constraint_gate
  )
  stagnation = harness.SequentialStagnationDetector(
      enabled=cfg.enable_stagnation_detector
  )
  coverage = harness.DocumentCoverageTracker(enabled=cfg.enable_coverage_audit)

  mcp = MCPRegistry(session)
  await mcp.connect()
  all_tools = BASE_TOOLS + mcp.extra_functions
  read_only_tools = BASE_TOOLS[:5] + mcp.extra_functions

  total = session.time_left()
  effective_total = total if total is not None else 3600.0

  def until(share):
    return 0 if total is None else total * share

  task = session.instruction
  tree_res = await session.exec(
      "find . -maxdepth 5 -type f 2>/dev/null | sort | head -n 120"
  )
  file_tree = tree_res.get("output", "").strip()
  corpus_digest = ""
  if cfg.enable_corpus_indexer:
    idx_res = await session.exec(harness.build_corpus_index_cmd())
    if idx_res.get("exit_code") == 0:
      corpus_digest = idx_res.get("output", "").strip()
      coverage.load_from_digest(corpus_digest)
  plan_input = task
  if file_tree:
    plan_input = f"{task}\n\n## Workspace Files (auto-discovered)\n{file_tree}"
  if corpus_digest:
    plan_input += (
        "\n\n## Deterministic Document Index (0-token pre-scan; full index at"
        " /tmp/_ple_corpus_index.txt — inspect ALL [HIGH] addenda/submittals/"
        f"memos/surveys so no governing constraint is missed)\n{corpus_digest}"
    )

  plan = await agent(
      session,
      conversation(PLANNER, session, plan_input, mcp_note=mcp.prompt_note),
      read_only_tools,
      until(1 - PLAN_SHARE),
      memory,
      mcp,
      gate=gate,
      max_turns=8,
      constraint_gate=constraint_gate,
      coverage=coverage,
  )
  domain = polarizer.detect_domain(task, file_tree, plan)
  checklist = polarizer.checklist_for(domain)
  solver_hint = polarizer.solver_hint_for(domain)
  memory.record("plan_anchor", plan[:400], kind="anchor", pinned=True)
  await session.log(
      f"ablation={cfg} domain={domain} mcp_tools={len(mcp.tools_map)} "
      f"indexed_chars={len(corpus_digest)} plan={plan[:800]}"
  )

  pinned_block = memory.format_context()
  work_prompt = (
      f"{task}\n\n## Workspace Files\n{file_tree}\n\n"
      f"## Plan\n{plan}\n\n## Domain Checklist ({domain})\n{checklist}\n\n"
      f"## Constraint-First Solver Strategy ({domain})\n{solver_hint}"
  )
  if corpus_digest:
    work_prompt += (
        "\n\n## Deterministic Document Index (full index at /tmp/_ple_corpus_index.txt)\n"
        f"{corpus_digest[:4500]}"
    )
  if pinned_block:
    work_prompt += f"\n\n## {pinned_block}"
  work = conversation(
      WORKER, session, work_prompt, mcp_note=mcp.prompt_note
  )
  summary = await agent(
      session,
      work,
      all_tools,
      until(CHECK_SHARE),
      memory,
      mcp,
      gate=gate,
      final=True,
      max_turns=110,
      constraint_gate=constraint_gate,
      stagnation=stagnation,
      coverage=coverage,
  )

  left = session.time_left()
  pre_decision = gate.decide_before_verify(
      left if left is not None else effective_total, effective_total
  )
  await session.log(f"gate_pre_verify={pre_decision}")

  if pre_decision.should_verify:
    for round_idx in range(pre_decision.max_fix_rounds + 1):
      precheck_ok = True
      precheck_note = ""
      proxy_report = ""
      if cfg.enable_exec_precheck or cfg.enable_constraint_gate:
        precheck_ok, precheck_note, proxy_report = await run_deterministic_precheck(
            session,
            memory,
            constraint_gate=constraint_gate,
            enable_proxy_disagreement=cfg.enable_proxy_disagreement,
            coverage=coverage,
            round_idx=round_idx,
        )
        await session.log(f"precheck_r{round_idx}={precheck_ok}: {precheck_note[:600]}")

      if not precheck_ok:
        verdict = (
            "1. CRITICAL DETERMINISTIC PRECHECK / HARD-CONSTRAINT FAILURE:\n"
            f"{precheck_note}\n"
            "Fix every hard-constraint violation, Excel/archive error, or runtime "
            "failure by re-solving inside the feasible domain before finalizing."
        )
      else:
        mem_block = memory.format_context()
        cst_block = constraint_gate.format_summary()
        review = (
            f"## Task\n{task}\n\n## Domain Checklist ({domain})\n{checklist}"
            f"\n\n## Deterministic Precheck\n{precheck_note}"
            f"\n\n## Plan\n{plan}\n\n## Engineer Summary\n{summary}"
        )
        if proxy_report:
          review += (
              "\n\n## Proxy Disagreement Audit (Prioritize Verifying These Anomalies First)\n"
              f"{proxy_report}"
          )
        unread_report = coverage.format_unread_report()
        if unread_report:
          review += f"\n\n## {unread_report}"
        if cst_block:
          review += f"\n\n## {cst_block}"
        if mem_block:
          review += f"\n\n## {mem_block}"
        verdict = await agent(
            session,
            conversation(VERIFIER, session, review, mcp_note=mcp.prompt_note),
            read_only_tools,
            until(CHECK_SHARE / 2),
            memory,
            mcp,
            gate=gate,
            max_turns=12,
            constraint_gate=constraint_gate,
        )
      await session.log(f"verifier_round_{round_idx}={verdict[:800]}")
      memory.record(f"verdict_r{round_idx}", verdict[:400], kind="diagnostic")

      left_now = session.time_left()
      post_decision = gate.decide_after_verify(
          verdict,
          left_now if left_now is not None else effective_total,
          round_idx,
          pre_decision.max_fix_rounds,
      )
      await session.log(f"gate_post_verify_r{round_idx}={post_decision}")
      if not post_decision.should_fix:
        break
      memory.on_changepoint(reason=f"fix_round_{round_idx}")
      work.append({
          "role": "user",
          "content": (
              "A reviewer/precheck inspected your deliverables and found these"
              f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
              " summary."
          ),
      })
      summary = (
          await agent(
              session,
              work,
              all_tools,
              WRAP_UP_SEC,
              memory,
              mcp,
              gate=gate,
              final=True,
              max_turns=45,
              constraint_gate=constraint_gate,
          )
          or summary
      )

  await session.log(
      f"harness_stats verify_calls={gate.verify_calls} fix_rounds={gate.fix_rounds} "
      f"in_tokens={gate.input_tokens_used} out_tokens={gate.output_tokens_used} "
      f"mem_evicted={memory.evicted_count} mem_resets={memory.reset_count} "
      f"constraints={len(constraint_gate.records)} violations={len(constraint_gate.violations())} "
      f"sr_alarms={stagnation.alarms} high_doc_cov={coverage.coverage_ratio():.2f}"
  )
  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)
