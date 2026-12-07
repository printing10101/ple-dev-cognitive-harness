# Copyright 2026 Google LLC (derived from PLE plan-verify starter)
# Licensed under the Apache License, Version 2.0.

"""Plan-work-verify harness augmented with developmental cognitive-economics
controls (BudgetGate, SlotMemoryManager, and DomainPolarizer).
"""

import asyncio
import json
import os
import re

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
RESULT_CHARS = 20_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "16000"))
CACHE_MARK = "claude" in MODEL.lower()
PLAN_SHARE = 0.1
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = (
    "You plan an engineering task that another engineer will carry out in a"
    " Linux container with no internet access. Inspect the task's files with"
    " your tools (bash starts in {workdir}), but do not create or change any"
    " file. Then reply with the plan: each deliverable with its exact path and"
    " format, what it must contain, the data and method to use, and how to"
    " check it."
)

WORKER = (
    "You are an expert engineer working on a task in a Linux container with no"
    " internet access. Your tools act inside it, and bash starts in {workdir}."
    " A plan for the task follows it; use it, and correct it where the files"
    " show it is wrong. Compute with code, not by hand. Write each deliverable"
    " exactly where and in the format the task asks, then open it again to"
    " check it. When you are done, reply without calling a tool: a short"
    " summary of each deliverable, where it is, and the key results."
)

VERIFIER = (
    "You check an engineer's work on a task in a Linux container. You get the"
    " task, the plan, and the engineer's summary of what was delivered. Open"
    " every deliverable with your tools (bash starts in {workdir}) and check it"
    " against the task: the path, the format, every part the task asks for, and"
    " the key numbers, recomputed. Do not create or change any file. If"
    " everything holds, reply with the single word PASS and nothing else."
    " Otherwise reply with a numbered list of the gaps, each specific enough"
    " to fix."
)


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]
READ_ONLY = TOOLS[:2]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS`."""
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Marks system and newest message with cache_control for Claude."""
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


async def run_tool(session, fn, memory: harness.SlotMemoryManager):
  """Executes a single tool call and updates SlotMemoryManager."""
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
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    memory.record(
        f"tool_err_{memory.step}",
        f"{name} failed: {exc}",
        kind="diagnostic",
    )
    return f"error: {type(exc).__name__}: {exc}"


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` chars."""
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry."""
  status = getattr(exc, "status_code", None)
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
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


def conversation(system, session, prompt):
  """Creates the initial `[system, user]` message list for a role."""
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
      {"role": "user", "content": prompt},
  ]


async def agent(
    session,
    messages,
    tools,
    until,
    memory: harness.SlotMemoryManager,
    final: bool = False,
):
  """Runs the tool-calling loop on `messages` until the model answers."""
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  while True:
    left = session.time_left()
    wrap_up = left is not None and left < until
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
      reply = await asyncio.wait_for(
          client.chat.completions.create(**kwargs),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)
      if message.content:
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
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
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"], memory)
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )


async def solve(session):
  """Executes planner -> worker -> gated verifier/fix loop for `session`."""
  cfg = harness.AblationConfig()
  gate = harness.BudgetGate(
      enabled=cfg.enable_budget_gate,
      min_verify_sec=MIN_STEP_SEC,
      min_fix_sec=MIN_STEP_SEC + 60,
      base_max_fix_rounds=MAX_FIX_ROUNDS,
  )
  memory = harness.SlotMemoryManager(
      enabled=cfg.enable_slot_memory,
      max_slots=cfg.max_memory_slots,
  )
  polarizer = harness.DomainPolarizer(enabled=cfg.enable_domain_polarization)

  total = session.time_left()
  effective_total = total if total is not None else 3600.0

  def until(share):
    return 0 if total is None else total * share

  task = session.instruction
  plan = await agent(
      session,
      conversation(PLANNER, session, task),
      READ_ONLY,
      until(1 - PLAN_SHARE),
      memory,
  )
  domain = polarizer.detect_domain(task, plan)
  checklist = polarizer.checklist_for(domain)
  memory.record("plan_anchor", plan[:400], kind="anchor", pinned=True)
  await session.log(
      f"ablation={cfg} domain={domain} plan={plan[:800]}"
  )

  work_prompt = f"{task}\n\n## Plan\n{plan}\n\n## Domain Checklist ({domain})\n{checklist}"
  work = conversation(WORKER, session, work_prompt)
  summary = await agent(
      session, work, TOOLS, until(CHECK_SHARE), memory, final=True
  )

  left = session.time_left()
  pre_decision = gate.decide_before_verify(
      left if left is not None else effective_total, effective_total
  )
  await session.log(f"gate_pre_verify={pre_decision}")

  if pre_decision.should_verify:
    for round_idx in range(pre_decision.max_fix_rounds + 1):
      mem_block = memory.format_context()
      review = (
          f"## Task\n{task}\n\n## Domain Checklist ({domain})\n{checklist}"
          f"\n\n## Plan\n{plan}\n\n## Engineer Summary\n{summary}"
      )
      if mem_block:
        review += f"\n\n## {mem_block}"
      verdict = await agent(
          session,
          conversation(VERIFIER, session, review),
          READ_ONLY,
          until(CHECK_SHARE / 2),
          memory,
      )
      await session.log(f"verifier_round_{round_idx}={verdict[:800]}")
      memory.record(
          f"verdict_r{round_idx}",
          verdict[:400],
          kind="diagnostic",
      )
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
              "A reviewer checked your files and found these"
              f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
              " summary."
          ),
      })
      summary = (
          await agent(
              session, work, TOOLS, WRAP_UP_SEC, memory, final=True
          )
          or summary
      )

  await session.log(
      f"harness_stats verify_calls={gate.verify_calls} fix_rounds={gate.fix_rounds} "
      f"mem_evicted={memory.evicted_count} mem_resets={memory.reset_count}"
  )
  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)
