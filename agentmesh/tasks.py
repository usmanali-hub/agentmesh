"""Deterministic labelled task generation.

Tasks are generated from a seed, so the evaluation set is exactly
reproducible and every gold answer is known by construction. Gold values
are computed here with plain Python (``eval`` on a generator-built
expression, ``len(text.split())``, direct corpus reads) — not by calling
the worker or checker tools — so the labels do not inherit a tool bug.

This is a synthetic task family (arithmetic, corpus lookup, text
statistics). It measures the loop mechanics — planning order, checker
catches, retries, budgets — not general agent ability.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .corpus import CORPUS
from .types import Value

_SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "agents that check their own work fail less often",
    "a planner a worker and a checker walk into a loop",
    "measure twice and cut once said the careful engineer",
    "small tools composed well beat one large guess",
    "the report is due on friday morning at nine",
    "retry budgets keep a bad step from eating the day",
    "honest numbers include the baseline next to the result",
    "deterministic tests make failures easy to reproduce",
    "a trace of every message makes debugging possible",
]


@dataclass
class LabelledTask:
    task_id: str
    task: str
    valid: bool
    # Gold answers by 1-indexed written step position; empty if invalid.
    gold: dict[int, Value] = field(default_factory=dict)
    note: str = ""


def _calc_expression(rng: random.Random) -> tuple[str, Value]:
    a, b, c = (rng.randint(2, 60) for _ in range(3))
    op1, op2 = rng.choice("+-*"), rng.choice("+-*")
    style = rng.randint(0, 2)
    if style == 0:
        expr = f"({a} {op1} {b}) {op2} {c}"
    elif style == 1:
        expr = f"{a} {op1} {b} {op2} {c}"
    else:
        expr = f"{a} * {b} {op1} {c}"
    return expr, eval(expr)  # noqa: S307 - generator-built ints/operators


def _gold_text(metric: str, text: str) -> Value:
    words = text.split()
    if metric == "word_count":
        return len(words)
    if metric == "unique_word_count":
        return len({w.lower() for w in words})
    if metric == "vowel_count":
        return sum(text.lower().count(v) for v in "aeiou")
    if metric == "char_count":
        return len(text)
    if metric == "longest_word_length":
        return max(len(w) for w in words)
    raise AssertionError(metric)


def _valid_task(rng: random.Random, task_id: str) -> LabelledTask:
    n_steps = rng.randint(2, 5)
    # Build steps in dependency order first, tracking numeric results so
    # a later calc can reference earlier ones; shuffle for presentation.
    built: list[tuple[str, Value]] = []  # (step text template, gold)
    numeric_positions: list[int] = []    # indices into `built`
    for i in range(n_steps):
        kind = rng.choices(["calc", "lookup", "text"],
                           weights=[5, 3, 3])[0]
        if i == n_steps - 1 and numeric_positions and rng.random() < 0.7:
            kind = "aggregate"
        if kind == "calc":
            expr, gold = _calc_expression(rng)
            built.append((f"calc: {expr}", gold))
            numeric_positions.append(i)
        elif kind == "lookup":
            key = rng.choice(sorted(CORPUS))
            field_name = rng.choice(sorted(CORPUS[key]))
            gold = CORPUS[key][field_name]
            built.append((f"lookup: {field_name} of {key}", gold))
            if isinstance(gold, int):
                numeric_positions.append(i)
        elif kind == "text":
            metric = rng.choice(["word_count", "unique_word_count",
                                 "vowel_count", "char_count",
                                 "longest_word_length"])
            sentence = rng.choice(_SENTENCES)
            built.append((f"text: {metric} of '{sentence}'",
                           _gold_text(metric, sentence)))
            numeric_positions.append(i)
        else:  # aggregate over 1-2 earlier numeric steps
            refs = rng.sample(numeric_positions,
                              k=min(len(numeric_positions),
                                    rng.randint(1, 2)))
            op = rng.choice(["+", "*", "-"])
            template = f"calc: " + f" {op} ".join(f"@{r}" for r in refs)
            if rng.random() < 0.5:
                template += f" {rng.choice('+-')} {rng.randint(2, 20)}"
            built.append((template, None))  # gold filled after shuffle
            numeric_positions.append(i)

    order = list(range(n_steps))
    if rng.random() < 0.6:
        rng.shuffle(order)
    position_of = {built_index: pos + 1
                   for pos, built_index in enumerate(order)}
    texts: list[str] = []
    gold: dict[int, Value] = {}
    # Gold for aggregates needs referenced golds; built order guarantees
    # references point backwards in `built`, so resolve in built order.
    built_gold: list[Value] = [g for _, g in built]
    for i, (template, value) in enumerate(built):
        if value is None:
            expr = template.removeprefix("calc: ")
            for ref in sorted(set(int(t[1:]) for t in expr.split()
                                  if t.startswith("@"))):
                expr = expr.replace(f"@{ref}", f"({built_gold[ref]!r})")
            built_gold[i] = eval(expr)  # noqa: S307 - generator-built
    for built_index in order:
        template, _ = built[built_index]
        text = template
        for ref in sorted(set(int(t[1:]) for t in text.split()
                              if t.startswith("@")), reverse=True):
            text = text.replace(f"@{ref}", f"${position_of[ref]}")
        texts.append(text)
        gold[position_of[built_index]] = built_gold[built_index]
    shuffled = order != sorted(order)
    return LabelledTask(task_id=task_id, task="; ".join(texts), valid=True,
                        gold=gold,
                        note="shuffled" if shuffled else "in-order")


_INVALID_BUILDERS = [
    ("unknown lookup key",
     lambda rng: f"lookup: capital of Atlantis; calc: {rng.randint(2,9)} + 3"),
    ("unknown text metric",
     lambda rng: "text: syllable_count of 'hello world'; calc: 2 + 2"),
    ("reference out of range",
     lambda rng: f"calc: $9 + {rng.randint(2, 9)}; calc: 3 * 4"),
    ("dependency cycle",
     lambda rng: "calc: $2 + 1; calc: $1 + 1"),
    ("unknown field",
     lambda rng: "lookup: population of France; calc: 5 - 2"),
]


def generate_tasks(count: int = 300, seed: int = 42,
                   invalid_fraction: float = 0.07) -> list[LabelledTask]:
    """Generate ``count`` labelled tasks deterministically from ``seed``."""
    rng = random.Random(f"agentmesh-tasks:{seed}")
    n_invalid = round(count * invalid_fraction)
    tasks: list[LabelledTask] = []
    for i in range(count):
        task_id = f"task-{i:04d}"
        if i < n_invalid:
            note, build = _INVALID_BUILDERS[i % len(_INVALID_BUILDERS)]
            tasks.append(LabelledTask(task_id=task_id, task=build(rng),
                                      valid=False, note=f"invalid: {note}"))
        else:
            tasks.append(_valid_task(rng, task_id))
    rng.shuffle(tasks)
    return tasks
