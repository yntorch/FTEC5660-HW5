#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. Deliberately contain NO house style: the
# desk's convention is discovered at runtime from learn/check only.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text. Read the "
    "row whose label matches the question and the years the question names."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"formula": "<calculation>", "answer": <a number>}
"formula" must use only numbers copied from the report and + - * / ** ( ) abs.
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


# ---------------------------------------------------------------------------
# Rule-discovery agent. Everything here is generic: no desk, no formula, and
# no file is ever read. Rules are proposed by llm_creative and are accepted
# only when the numbers supplied to improve() support them.
# ---------------------------------------------------------------------------

KINDS = ("change", "growth", "share", "by_how_much", "average", "ratio")
OPERANDS = ("v1", "v2", "n", "n1", "d1", "n2", "d2")
BUDGET_HARD = 1350       # stop well before MAX_CALLS = 1500
DEADLINE_SEC = 20 * 60   # leave time for the provided test pass
KEEP_MARGIN = 2.0        # one question out of 100 is noise
ROUNDING_RE = re.compile(r"round|decimal|nearest|\bdigit\b", re.I)
PROPOSE_SYSTEM = (
    "You write general rules for kinds of annual-report questions. "
    "Reply only with the requested JSON. A rule must apply to a whole kind "
    "of question: never mention a company, a table title, or a number from "
    "the examples. Never introduce rounding."
)

try:  # structured output is optional; plain ask() is the fallback
    from pydantic import BaseModel, Field

    class RuleProposal(BaseModel):
        rules: list[dict[str, Any]] = Field(default_factory=list)
except Exception:  # pragma: no cover - langchain-core normally supplies pydantic
    RuleProposal = None


def kind_of(question: str) -> str:
    """Classify by wording only. The wording is the same on every desk."""
    q = str(question).strip().lower()
    if q.startswith("what was the change in"):
        return "change"
    if q.startswith("what was the growth in"):
        return "growth"
    if "as a share of" in q:
        return "share"
    if q.startswith("by how much did"):
        return "by_how_much"
    if q.startswith("what was the average"):
        return "average"
    if q.startswith("what was the ratio"):
        return "ratio"
    return "other"


def valid_expr(expr: Any) -> bool:
    """A calc()-safe expression over the generic operand names only.

    round() is deliberately rejected: the handout reports an optimizer that
    added rounding and lost eight questions.
    """
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 200:
        return False
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except Exception:
        return False
    binary = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    operators = binary + (ast.USub, ast.UAdd)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load) + operators):
            continue
        if (isinstance(node, ast.Constant)
                and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)):
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, binary):
            continue
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            continue
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id != "abs"
                    or node.keywords or len(node.args) != 1):
                return False
            continue
        if isinstance(node, ast.Name) and (node.id in OPERANDS or node.id == "abs"):
            continue
        return False
    return True


def rule_value(rule: dict | None, operands: dict) -> float | None:
    """Evaluate a rule numerically against one item's cached operands."""
    if not rule or not valid_expr(rule.get("expr")):
        return None
    expr = rule["expr"]
    needed = [name for name in OPERANDS if re.search(r"\b" + name + r"\b", expr)]
    if any(operands.get(name) is None for name in needed):
        return None
    text = expr
    for name in needed:
        text = re.sub(r"\b" + name + r"\b", repr(float(operands[name])), text)
    value = calc(text)
    if value is None or not math.isfinite(value):
        return None
    if rule.get("sign") == "absolute":
        value = abs(value)
    if rule.get("scale") == "percent":
        value *= 100
    return value


def clean_cell(text: Any) -> str:
    """Normalise a printed cell for a substring check against the report."""
    text = re.sub(r"[$,%()]", "", str(text or ""))
    return re.sub(r"\s+", "", text)


def extract_operands(llm: Any, items: list[dict]) -> dict[str, dict]:
    """One style-free call per item. Never computes the answer."""
    system = (
        "You extract numbers from an annual-report table and its notes. "
        "Do not compute anything and do not answer the question. Reply with "
        "JSON only."
    )
    instruction = (
        "Return JSON with: v1 (subject value at the first year named), v2 "
        "(subject value at the second or named year), n (number of year steps "
        "between them), n1/d1 (numerator and denominator at the first year "
        "for a share or ratio), n2/d2 (the same at the second year). Use null "
        "for fields that do not apply. In 'raw', repeat the printed cell "
        "string for every number you set."
    )

    def one(item: dict) -> tuple[str, dict]:
        obj = parse_json(ask(llm, system, item["report"] + "\n\nQUESTION: "
                             + item["question"] + "\n\n" + instruction))
        raw = obj.get("raw") if isinstance(obj.get("raw"), dict) else {}
        report = clean_cell(item["report"])
        operands: dict[str, float] = {}
        for name in OPERANDS:
            value = to_float(obj.get(name))
            if value is None:
                continue
            printed = clean_cell(raw.get(name))
            if printed and printed not in report:
                continue
            operands[name] = value
        return item["id"], operands

    cache: dict[str, dict] = {}
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            for key, value in pool.map(one, items):
                cache[key] = value
    except Exception as exc:
        print(f"  (operand extraction failed: {str(exc)[:80]})")
    return cache


def normalise_scale(value: Any) -> str:
    """Models emit 1, 100, 'none', 'percentage' etc.; accept all of them."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "percent" if abs(float(value) - 100.0) < 1e-9 else "none"
    text = str(value or "").lower()
    return "percent" if ("percent" in text or "%" in text or text.strip() == "100") else "none"


def normalise_sign(value: Any) -> str:
    text = str(value or "").lower()
    words = ("abs", "nonnegative", "non-negative", "magnitude", "positive only")
    return "absolute" if any(word in text for word in words) else "signed"


def valid_rule(raw: Any) -> dict | None:
    """Canonicalise and validate one proposed rule."""
    if not isinstance(raw, dict):
        return None
    if raw.get("kind") not in KINDS or not valid_expr(raw.get("expr")):
        return None
    scale = normalise_scale(raw.get("scale", "none"))
    sign = normalise_sign(raw.get("sign", "signed"))
    hint = str(raw.get("hint", "")).strip()
    without_placeholders = re.sub(r"\b(?:19|20)\d{2}\b", "",
                                  re.sub(r"\b[yn][12]\b", "", hint, flags=re.I))
    if (not hint or len(hint) > 200 or ROUNDING_RE.search(hint)
            or re.search(r"\d", without_placeholders)):
        return None
    return {"kind": raw["kind"], "expr": raw["expr"].strip(), "scale": scale,
            "sign": sign, "units": str(raw.get("units", "table"))[:40], "hint": hint,
            "pattern": str(raw.get("pattern", ""))[:200]}


def local_accuracy(rule: dict | None, learn: list[dict],
                   cache: dict[str, dict], kind: str) -> tuple[float, int]:
    subset = [i for i in learn if kind_of(i["question"]) == kind]
    if not rule or not subset:
        return 0.0, len(subset)
    hits = sum(1 for i in subset
               if is_correct(rule_value(rule, cache.get(i["id"], {})), i["answer"]))
    return 100.0 * hits / len(subset), len(subset)


def propose(creative: Any, card: dict, unresolved: list[str], learn: list[dict],
            cache: dict[str, dict], mistakes: list[str],
            diverse: bool = False) -> list[dict]:
    """Ask llm_creative for 2-3 candidates per unresolved kind."""
    found: list[dict] = []
    for kind in unresolved:
        examples = [f"QUESTION: {i['question']}\nCORRECT NUMBER: {i['answer']}"
                    for i in learn if kind_of(i["question"]) == kind][:3]
        current = json.dumps(card.get(kind, {}), ensure_ascii=False)
        instruction = (
            f"QUESTION KIND: {kind}\nCURRENT RULE: {current}\n\n"
            f"ANSWERED EXAMPLES (numbers only, no formula given):\n"
            + "\n".join(examples) + "\n\n"
            f"MISTAKES TO FIX:\n" + "\n".join(mistakes[:8]) + "\n\n"
            "Return 2-3 candidate JSON rules for this kind, each with keys "
            "kind, expr, scale, sign, units, hint, pattern. expr uses only "
            "v1 v2 n n1 d1 n2 d2 and + - * / ** ( ) abs. scale must be 1 "
            "(no conversion) or 100 (percentage); sign must be signed or "
            "absolute. "
            + ("Include both an absolute reading (a difference, sum or level) "
               "and a relative reading (a ratio or a percentage of another "
               "value); do not repeat the same reading three times. " if diverse else
               "Each new rule must differ from the current rule in exactly "
               "one of expr, scale, sign, units or operand mapping. ")
            + "No company names, no digits in hint, no rounding."
        )
        raw: Any = None
        try:
            if RuleProposal is not None:
                structured = creative.with_structured_output(RuleProposal)
                reply = structured.invoke([("system", PROPOSE_SYSTEM),
                                           ("user", instruction)])
                raw = getattr(reply, "rules", None)
        except Exception:
            raw = None
        if not raw:
            obj = parse_json(ask(creative, PROPOSE_SYSTEM, instruction))
            raw = obj.get("rules") or ([obj] if obj.get("expr") else [])
        if isinstance(raw, dict):
            raw = [raw]
        for item in raw or []:
            if isinstance(item, dict):
                item.setdefault("kind", kind)
                found.append(item)
    return found


def select_per_kind(base: dict, proposals: list[dict], learn: list[dict],
                    cache: dict[str, dict], kinds: list[str]) -> dict:
    """Pick the best validated candidate per kind, fitted on learn only."""
    chosen = dict(base)
    for kind in kinds:
        incumbent = chosen.get(kind)
        best, best_acc = incumbent, local_accuracy(incumbent, learn, cache, kind)[0]
        for raw in proposals:
            rule = valid_rule(raw)
            if not rule or rule["kind"] != kind:
                continue
            # Expand the generic grammar locally: the model may propose a
            # fraction where the desk reports a percentage (or omit a sign).
            variants = [rule]
            for field, options in (("scale", ("none", "percent")),
                                   ("sign", ("signed", "absolute"))):
                variants.extend(dict(candidate, **{field: option})
                                for candidate in variants[:]
                                for option in options
                                if candidate[field] != option)
            # A negative base makes a ratio change sign; abs(v1) is a generic
            # alternative operand mapping, not a desk-specific rule.
            for candidate in variants[:]:
                if re.search(r"\bv1\b", candidate["expr"]):
                    variants.append(dict(
                        candidate,
                        expr=re.sub(r"\bv1\b", "abs(v1)", candidate["expr"])))
            for candidate in variants:
                accuracy, count = local_accuracy(candidate, learn, cache, kind)
                if count < 5:
                    continue
                threshold = 60.0 if count < 8 else 80.0
                if accuracy >= threshold and (
                        accuracy > best_acc
                        or (accuracy == best_acc and incumbent
                            and len(candidate["expr"]) < len(incumbent.get("expr", "")))):
                    best, best_acc = candidate, accuracy
        if best:
            chosen[kind] = best
    return chosen


def hypothesis_fallback(creative: Any, items: list[dict], kind: str) -> dict | None:
    """If operands cannot be fitted, let the optimizer reason from full examples."""
    if not items:
        return None
    shown = "\n\n".join(
        f"REPORT:\n{i['report']}\n\nQUESTION: {i['question']}\n"
        f"DESK'S NUMBER: {i['answer']}" for i in items[:2])
    obj = parse_json(ask(
        creative, PROPOSE_SYSTEM,
        "These examples show a question kind and the desk's number, but not "
        "the calculation. Infer one general JSON rule for this kind. Return "
        f"kind, expr, scale, sign, units, hint, pattern. KIND: {kind}\n\n{shown}"))
    obj.setdefault("kind", kind)
    return valid_rule(obj)


def sample_mistakes(rows: list[dict], per_kind: int = 2, total: int = 8) -> list[str]:
    """Round-robin across kinds: never eight copies of the same error."""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if not row["correct"]:
            grouped.setdefault(kind_of(row["question"]), []).append(row)
    picked: list[str] = []
    for kind in sorted(grouped):
        for row in grouped[kind][:per_kind]:
            safe = dict(row)
            safe.setdefault("report", "")
            picked.append(mistake_text(safe))
    return picked[:total]


def diagnose(card: dict, cache: dict[str, dict], learn: list[dict],
             learn_rows: list[dict]) -> dict[str, dict]:
    """Classify each wrong answer using both the rule and the analyst."""
    by_id = {row["id"]: row for row in learn_rows}
    result: dict[str, dict] = {}
    for item in learn:
        row = by_id.get(item["id"])
        if not row or row["correct"]:
            continue
        kind = kind_of(item["question"])
        rule = card.get(kind)
        value = rule_value(rule, cache.get(item["id"], {}))
        target = float(item["answer"])
        if not rule:
            label = "D0"  # no rule learned yet, not an extraction failure
        elif value is None:
            label = "D3"
        elif is_correct(value, target):
            label = "D2"
        elif is_correct(abs(value), target) or is_correct(-value, target):
            label = "D4"
        elif is_correct(value * 100, target) or is_correct(value / 100, target):
            label = "D5"
        else:
            label = "D1"
        counts = result.setdefault(kind, {})
        counts[label] = counts.get(label, 0) + 1
    return result


def audit_card(card: dict) -> bool:
    """Reject any learned instruction that introduces rounding."""
    for rule in card.values():
        if not valid_expr(rule.get("expr")) or ROUNDING_RE.search(str(rule.get("hint", ""))):
            return False
    return True


OPERAND_GLOSSARY = {
    "change": "v1 is the value in the first named year, v2 in the second, n is the number of year steps",
    "growth": "v1 is the value in the first named year, v2 in the second, n is the number of year steps",
    "share": "n1/d1 are numerator and denominator in the first year, n2/d2 in the second; subtract the first-year share from the second-year share (n2/d2 - n1/d1); never swap the years",
    "by_how_much": "v1 is the value in the first named year, v2 in the second",
    "average": "v1 and v2 are the values in the two named years",
    "ratio": "n1/d1 are the two named rows in the named year",
}


def render(card: dict) -> str:
    """Render rules deterministically from expr/scale/sign, not the model's hint.

    A prose hint can contradict the fitted formula (e.g. say 'fraction' for a
    percent rule), so it is kept in the card for reporting but not shipped.
    """
    if not card:
        return INITIAL_INSTRUCTIONS
    lines = [INITIAL_INSTRUCTIONS, "",
             "HOW THIS DESK ANSWERS (learned from its answered questions):"]
    for kind in KINDS:
        rule = card.get(kind)
        if not rule:
            continue
        line = (f"- {kind}: {OPERAND_GLOSSARY.get(kind, '')}. "
                f"Compute exactly {rule['expr']}.")
        if rule.get("scale") == "percent":
            line += " Multiply by 100 and write the number as a percentage (12.5 means 12.5%)."
        if rule.get("sign") == "absolute":
            line += " Report the positive magnitude of the result."
        else:
            line += " Keep the sign of the result."
        lines.append(line)
    lines.append("Never round: keep at least four decimals. Amounts stay in "
                 "table units; percentages are written as plain numbers.")
    return "\n".join(lines)


def history_row(round_no: int, phase: str, score_value: float, card: dict,
                kept: bool, extra: dict | None = None) -> dict:
    row = {"round": round_no, "phase": phase, "check_score": float(score_value),
           "kept": bool(kept), "instructions": render(card),
           "rules_json": json.dumps(card, ensure_ascii=False, sort_keys=True),
           "rounding_audit": "clean" if audit_card(card) else "rejected"}
    for key, value in (extra or {}).items():
        row[key] = (json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list)) else value)
    return row


def plain_loop(llm: Any, creative: Any, learn: list[dict], check: list[dict],
               best: str, best_score: float, history: list[dict],
               rounds: int, deadline: float) -> tuple[str, float, list[dict]]:
    """Known-good Tutorial 11 fallback if the rule pipeline fails."""
    for round_no in range(1, rounds + 1):
        if llm.calls() >= BUDGET_HARD or time.time() > deadline:
            break
        try:
            _, learn_rows = score(llm, best, learn)
        except Exception:
            break
        prompt = ("Current instructions:\n" + best + "\n\nMistakes:\n"
                  + "\n".join(sample_mistakes(learn_rows, per_kind=3, total=12)))
        candidate = ask(creative, PROPOSE_SYSTEM + " Rewrite the instructions.", prompt)
        if not candidate.strip() or candidate == best:
            continue
        try:
            new_score, _ = score(llm, candidate, check)
        except Exception:
            break
        kept = new_score >= best_score + KEEP_MARGIN
        if kept:
            best, best_score = candidate, new_score
        history.append(history_row(round_no, "fallback", best_score, {}, kept,
                                   {"note": "Tutorial 11 fallback"}))
    return best, best_score, history


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question. One call normally, two if the reply is unusable."""
    user = item["report"] + "\n\nQUESTION: " + item["question"]

    def parse_reply(reply: str) -> float | None:
        obj = parse_json(reply)
        own = to_float(obj.get("answer"))
        computed = calc(obj.get("formula", "")) if isinstance(obj.get("formula"), str) else None
        if computed is not None and not math.isfinite(computed):
            computed = None
        if computed is not None and (own is None
                                     or abs(computed - own) <= 0.20 * max(abs(own), 1e-9)):
            return computed
        return own if own is not None else computed

    value = parse_reply(ask(llm, instructions + "\n" + ANSWER_FORMAT, user))
    if value is not None:
        return value
    retry = ask(llm, instructions + "\n" + ANSWER_FORMAT
                + "\nReply with JSON only and include a numeric answer.", user)
    value = parse_reply(retry)
    return value if value is not None else to_float(parse_json(retry).get("answer"))


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Learn a desk's answer rules, validate on check, return best text+history."""
    started = time.time()
    deadline = started + DEADLINE_SEC
    history: list[dict] = []

    def out_of_time() -> bool:
        return llm.calls() >= BUDGET_HARD or time.time() > deadline

    try:
        baseline, _ = score(llm, INITIAL_INSTRUCTIONS, check)
    except Exception:
        baseline = 0.0
    best_text, best_score, card = INITIAL_INSTRUCTIONS, baseline, {}
    history.append(history_row(0, "init", baseline, {}, True))

    cache = extract_operands(llm, learn + check)
    if len(cache) < 0.5 * (len(learn) + len(check)):
        return plain_loop(llm, llm_creative, learn, check, best_text,
                          best_score, history, max(0, min(max_rounds, MAX_ROUNDS)),
                          deadline)

    try:
        first = propose(llm_creative, {}, list(KINDS), learn, cache, [], diverse=True)
        card = select_per_kind({}, first, learn, cache, list(KINDS))
    except Exception:
        card = {}

    pending: tuple[dict, float] | None = None
    stale = 0
    for round_no in range(1, max(0, min(max_rounds, MAX_ROUNDS)) + 1):
        if out_of_time():
            break
        # C1: score the current best analyst on learn to obtain real mistakes.
        try:
            probe = learn if round_no == 1 else learn[::2]
            _, learn_rows = score(llm, best_text, probe)
        except Exception:
            learn_rows = []
        diagnosis = diagnose(card, cache, learn, learn_rows)
        unresolved = [k for k in KINDS
                      if local_accuracy(card.get(k), learn, cache, k)[0] < 80.0]
        mistakes = sample_mistakes(learn_rows)

        try:
            proposals = propose(llm_creative, card, unresolved, learn, cache, mistakes)
        except Exception:
            proposals = []
        new_card = select_per_kind(card, proposals, learn, cache, unresolved)
        for kind in unresolved:
            if kind not in new_card:
                try:
                    hypothesis = hypothesis_fallback(
                        llm_creative, [i for i in learn if kind_of(i["question"]) == kind],
                        kind)
                    if hypothesis:
                        new_card[kind] = hypothesis
                except Exception:
                    pass
        if not audit_card(new_card) or out_of_time():
            history.append(history_row(round_no, "round", best_score, card, False,
                                       {"diagnosis": diagnosis, "note": "rejected"}))
            continue

        try:
            new_score, _ = score(llm, render(new_card), check)
        except Exception:
            new_score = 0.0
        gain = new_score - best_score
        kept = False
        if gain >= KEEP_MARGIN:
            best_text, best_score, card = render(new_card), new_score, new_card
            pending, stale, kept = None, 0, True
        elif gain >= 1.0:
            if pending and new_score >= pending[1] - 0.5:
                best_text, best_score, card = render(new_card), new_score, new_card
                pending, stale, kept = None, 0, True
            else:
                pending, stale = (new_card, new_score), stale + 1
        else:
            stale += 1
        history.append(history_row(round_no, "round", new_score, card, kept,
                                   {"diagnosis": diagnosis, "gain": gain,
                                    "calls": llm.calls()}))
        if best_score >= 90.0 or stale >= 2:
            break

    return (best_text or INITIAL_INSTRUCTIONS), history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
