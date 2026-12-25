"""Deterministic local tools, each in two independent implementations.

Workers use the ``worker_*`` functions; the checker uses the ``check_*``
functions, which are written differently on purpose (AST walk vs
shunting-yard with exact fractions, manual loops vs regex, dict lookup vs
linear scan) so a bug in one path is unlikely to be mirrored in the other.
"Unlikely" is not "impossible": a shared misunderstanding of the spec
(e.g. what counts as a word) would pass both. That is a named failure
mode in the README.

No LLM calls anywhere in this repo. Workers are these local tools.
"""
from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction

from .corpus import CORPUS, canonical_key
from .types import Step, ToolError, Value

TEXT_METRICS = ("word_count", "unique_word_count", "vowel_count",
                "char_count", "longest_word_length")

# ---------------------------------------------------------------- calc ---
# No ** on purpose: the checker's shunting-yard does not implement it,
# and worker/checker must cover exactly the same expression language.
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Mod: operator.mod}


def _substitute_refs(expression: str, answers: dict[int, Value]) -> str:
    def repl(match: re.Match) -> str:
        index = int(match.group(1))
        if index not in answers:
            raise ToolError(f"step ${index} has no result yet")
        value = answers[index]
        if isinstance(value, str):
            raise ToolError(f"step ${index} result {value!r} is not numeric")
        return f"({value!r})"
    return re.sub(r"\$(\d+)", repl, expression)


def worker_calc(expression: str, answers: dict[int, Value]) -> Value:
    """Evaluate an arithmetic expression by walking its AST."""
    substituted = _substitute_refs(expression, answers)
    try:
        tree = ast.parse(substituted, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"bad expression {expression!r}: {exc.msg}") from exc
    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> Value:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value,
                                                          (int, float)):
            raise ToolError(f"non-numeric constant {node.value!r}")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,
                                                    (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        try:
            result = _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ToolError("division by zero") from exc
        return result
    raise ToolError(f"unsupported expression element: {type(node).__name__}")


_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[+\-*/%()]")


def check_calc(expression: str, answers: dict[int, Value]) -> Value:
    """Evaluate via shunting-yard to RPN, in exact Fraction arithmetic."""
    substituted = _substitute_refs(expression, answers)
    tokens = _TOKEN_RE.findall(substituted)
    if "".join(tokens) != re.sub(r"\s+", "", substituted):
        raise ToolError(f"bad expression {expression!r}")
    precedence = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2,
                  "u+": 3, "u-": 3}
    output: list[str] = []
    stack: list[str] = []
    expect_operand = True
    for token in tokens:
        if token[0].isdigit():
            output.append(token)
            expect_operand = False
        elif token == "(":
            if not expect_operand:
                raise ToolError(f"bad expression {expression!r}")
            stack.append(token)
        elif token == ")":
            while stack and stack[-1] != "(":
                output.append(stack.pop())
            if not stack:
                raise ToolError(f"unbalanced parentheses in {expression!r}")
            stack.pop()
            expect_operand = False
        else:  # operator; unary +/- bind tightest (u+/u-)
            if expect_operand:
                if token not in "+-":
                    raise ToolError(f"bad expression {expression!r}")
                stack.append("u" + token)
                continue
            while (stack and stack[-1] != "("
                   and precedence[stack[-1]] >= precedence[token]):
                output.append(stack.pop())
            stack.append(token)
            expect_operand = True
    if expect_operand:
        raise ToolError(f"bad expression {expression!r}")
    while stack:
        if stack[-1] == "(":
            raise ToolError(f"unbalanced parentheses in {expression!r}")
        output.append(stack.pop())

    values: list[Fraction] = []
    for token in output:
        if token[0].isdigit():
            values.append(Fraction(token))
            continue
        if token in ("u+", "u-"):
            if not values:
                raise ToolError(f"bad expression {expression!r}")
            if token == "u-":
                values.append(-values.pop())
            continue
        if len(values) < 2:
            raise ToolError(f"bad expression {expression!r}")
        right, left = values.pop(), values.pop()
        if token == "+":
            values.append(left + right)
        elif token == "-":
            values.append(left - right)
        elif token == "*":
            values.append(left * right)
        elif token == "/":
            if right == 0:
                raise ToolError("division by zero")
            values.append(left / right)
        else:  # %
            if right == 0:
                raise ToolError("division by zero")
            values.append(left % right)
    if len(values) != 1:
        raise ToolError(f"bad expression {expression!r}")
    result = values[0]
    return result.numerator if result.denominator == 1 else float(result)


# ---------------------------------------------------------------- text ---
def worker_text(metric: str, text: str) -> Value:
    words = text.split()
    if metric == "word_count":
        return len(words)
    if metric == "unique_word_count":
        seen: list[str] = []
        for word in words:
            lowered = word.lower().strip(".,!?;:'\"")
            if lowered and lowered not in seen:
                seen.append(lowered)
        return len(seen)
    if metric == "vowel_count":
        return sum(1 for ch in text if ch.lower() in "aeiou")
    if metric == "char_count":
        return len(text)
    if metric == "longest_word_length":
        return max((len(w.strip(".,!?;:'\"")) for w in words), default=0)
    raise ToolError(f"unknown text metric {metric!r}")


def check_text(metric: str, text: str) -> Value:
    words = re.findall(r"\S+", text)
    if metric == "word_count":
        return len(words)
    if metric == "unique_word_count":
        return len({w.lower().strip(".,!?;:'\"") for w in words} - {""})
    if metric == "vowel_count":
        return len(re.findall(r"[aeiouAEIOU]", text))
    if metric == "char_count":
        return len(text)
    if metric == "longest_word_length":
        stripped = [re.sub(r"^[.,!?;:'\"]+|[.,!?;:'\"]+$", "", w)
                    for w in words]
        return max((len(w) for w in stripped), default=0)
    raise ToolError(f"unknown text metric {metric!r}")


# -------------------------------------------------------------- lookup ---
def worker_lookup(field: str, key: str) -> Value:
    canonical = canonical_key(key)
    if canonical is None:
        raise ToolError(f"unknown key {key!r}")
    entry = CORPUS[canonical]
    if field not in entry:
        raise ToolError(f"{canonical!r} has no field {field!r}")
    return entry[field]


def check_lookup(field: str, key: str) -> Value:
    # Linear scan instead of dict indexing: an independent code path.
    for candidate, entry in CORPUS.items():
        if candidate.lower() == key.strip().lower():
            for name, value in entry.items():
                if name == field:
                    return value
            raise ToolError(f"{candidate!r} has no field {field!r}")
    raise ToolError(f"unknown key {key!r}")


# ------------------------------------------------------------ dispatch ---
def run_worker_tool(step: Step, answers: dict[int, Value],
                    alternate: bool = False) -> Value:
    """Execute one step with the worker tools (or the alternate set)."""
    if alternate:
        return run_checker_tool(step, answers)
    if step.tool == "calc":
        return worker_calc(step.payload["expression"], answers)
    if step.tool == "text":
        return worker_text(step.payload["metric"], step.payload["text"])
    if step.tool == "lookup":
        return worker_lookup(step.payload["field"], step.payload["key"])
    raise ToolError(f"unknown tool {step.tool!r}")


def run_checker_tool(step: Step, answers: dict[int, Value]) -> Value:
    """Recompute one step with the checker's independent tools."""
    if step.tool == "calc":
        return check_calc(step.payload["expression"], answers)
    if step.tool == "text":
        return check_text(step.payload["metric"], step.payload["text"])
    if step.tool == "lookup":
        return check_lookup(step.payload["field"], step.payload["key"])
    raise ToolError(f"unknown tool {step.tool!r}")


def values_equal(a: Value, b: Value) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(float(a) - float(b)) <= 1e-9
