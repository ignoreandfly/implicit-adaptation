"""Calculator rule: when the response so far ends in an arithmetic expression followed by "=", the result is computed
and its tokens are forced, so the model never writes a wrong result for a calculation it has set up. The model still
chooses which numbers and operations to write (selection); only the result after "=" is replaced.

    "... so it grows 8 / 4 ="  ->  force " 2"   (then the model continues as usual)

Used as the optional cfg key "calc" of adapters.hewitt_rules.Rules (e.g. G + {"calc": 1}). The result is written as an
integer when it is one, else rounded to 2 decimals. After a forced result, digit tokens are blocked for one step so the
model cannot append digits to it. The result keeps the model's style: thousands commas if its operands had them, and if
the model's own next token after "=" is a "$", it writes the "$" first (see Rules._calc).
"""
import ast
import operator
import re

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
# an expression made of numbers, + - * / x ×, parentheses and $ signs, ending in "=" (optionally a space or "$" after)
_TAIL = re.compile(r"([\d$.,()+\-*/×x ]*\d[\d$.,()+\-*/×x ]*)=( ?\$?)$")
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ValueError("unsupported")


def fmt(v, commas=False):
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}" if commas else str(int(round(v)))
    out = f"{v:,.2f}" if commas else f"{v:.2f}"
    return out.rstrip("0").rstrip(".")


def result_for(text):
    """If text ends with '<arithmetic expression> =', return (string to append, value); else None."""
    m = _TAIL.search(text[-120:])
    if not m:
        return None
    expr, after = m.group(1), m.group(2)
    # keep from the first digit, "(" or "$" (drops a leading "x" from a word such as "box")
    s = re.sub(r"^[^\d($]*", "", expr).replace("$", "").replace("×", "*").replace("x", "*").strip()
    if not s or not re.search(r"\d\s*[-+*/]\s*[\d(]|\)\s*[-+*/]", s):  # needs at least one operation
        return None
    if s.count("(") != s.count(")"):
        return None
    commas = bool(re.search(r"\d,\d{3}", s))  # write the result the way the model wrote its operands
    s = _NUM.sub(lambda n: n.group(0).replace(",", ""), s)
    if re.search(r"\d\s+\d", s):  # "3 4 + 5": two numbers in a row, not one expression
        return None
    try:
        v = _eval(ast.parse(s, mode="eval"))
    except Exception:
        return None
    if abs(v) > 1e12:
        return None
    sep = "" if after else " "
    return sep + fmt(v, commas), v


if __name__ == "__main__":
    for t in ["so it grows 8 / 4 =", "total is 7500 + 1500 + 6000 = ", "cost $2,000 * 75 / 100 = $", "2 * (25 - 2) =",
              "Step 2 =", "a box 3 + 4 =", "12 + 10 + 30 =", "is 32 / 3 =", "100 - 20% =", "18 =", "3 4 + 5 ="]:
        print(repr(t), "->", result_for(t))
