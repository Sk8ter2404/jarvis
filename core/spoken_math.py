"""Spoken arithmetic: "what's 12 times 7", "144 divided by 12", "2 to the
power of 10" — recognised, and answered exactly.

WHY THIS EXISTS (2026-10-01, the 09-05 live diagnostic)
=======================================================
"X times Y" never reached the calculator. The local prompt router loads the
PYTHON SANDBOX section (run_python, the calculator) only on the words
"calculate" / "compute" / "math" / "python" / "what's the square", so a plain
"what's 12 times 7" shipped no calculator grammar at all and the local model
answered from its head — the one thing it is unreliable at. Operator WORDS
were in no keyword list, and a bare "times" cannot be one: "what times does
the store open" is not arithmetic. What makes a turn arithmetic is an operator
with a NUMBER ON BOTH SIDES.

Two consumers:

* ``is_arithmetic_request(text)`` — a number, an operator, a number anywhere
  in the turn. core.prompt_router loads PYTHON SANDBOX on it, so a longer
  turn ("what's 12 times 7 plus the 20 percent tip") still puts run_python in
  front of the model.
* ``answer(text)`` — the whole utterance is one arithmetic question (an
  optional "what's" / "how much is" / "calculate" lead, the expression, an
  optional "equal" / "make" tail). It is evaluated EXACTLY (fractions, the
  usual precedence, right-associative powers) and returned as a finished
  spoken line. core.fast_paths runs it before the LLM, so the answer is
  instant and cannot be wrong.

Operators: times / multiplied by / x / * / ×, divided by / over / / / ÷,
plus / +, minus / -, to the power of / raised to (the power of) / to the Nth
(power) / ^ / **, and the postfix squared / cubed. Numbers: digits (with
decimals and thousands commas) or number words ("twelve", "two hundred and
fifty", "one point five", "a thousand"), optionally "negative".

Stdlib only, no I/O, never raises.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import List, NamedTuple, Optional, Tuple, Union

# ── number words ───────────────────────────────────────────────────────────

_UNITS = {w: i for i, w in enumerate(
    ("zero one two three four five six seven eight nine ten eleven twelve "
     "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9}
_DIGIT_WORDS = {w: i for w, i in _UNITS.items() if i <= 9}
_NUMBER_WORDS = (set(_UNITS) | set(_TENS) | set(_SCALES)
                 | {"hundred", "and", "a", "point", "oh"})


def _words_to_int(words: List[str]) -> Optional[int]:
    """A whole number from number words ("two hundred and fifty", "a
    thousand", "twenty one"), or None when the run is not a well-formed
    number ("seven seven", "and five")."""
    if not words or words[-1] in ("and", "a"):
        return None
    total = 0
    group = 0            # the current < 1000 group
    last = None          # kind of the previous word
    for i, w in enumerate(words):
        if w == "a":
            # only "a hundred" / "a thousand" / "a million"
            if i + 1 >= len(words) or words[i + 1] not in (
                    "hundred", *tuple(_SCALES)):
                return None
            group = 1
            last = "a"
            continue
        if w == "and":
            if last not in ("hundred", "scale"):
                return None
            last = "and"
            continue
        if w in _UNITS:
            v = _UNITS[w]
            if last in ("unit", "teen"):
                return None
            if last == "tens" and v >= 10:
                return None
            if last == "tens" and v == 0:
                return None
            group += v
            last = "teen" if v >= 10 else "unit"
            continue
        if w in _TENS:
            if last in ("unit", "teen", "tens"):
                return None
            group += _TENS[w]
            last = "tens"
            continue
        if w == "hundred":
            if last not in ("unit", "a"):
                return None
            group = (group or 1) * 100
            last = "hundred"
            continue
        if w in _SCALES:
            if last in (None, "and", "scale"):
                return None
            total += (group or 1) * _SCALES[w]
            group = 0
            last = "scale"
            continue
        return None
    return total + group


def _parse_word_number(words: List[str]) -> Optional[Fraction]:
    """Number words, with an optional "point" + digit words decimal part
    ("one point five", "point two five")."""
    if "point" in words:
        k = words.index("point")
        whole_w, frac_w = words[:k], words[k + 1:]
        whole = _words_to_int(whole_w) if whole_w else 0
        if whole is None or not frac_w:
            return None
        digits = []
        for w in frac_w:
            if w == "oh":
                digits.append("0")
            elif w in _DIGIT_WORDS:
                digits.append(str(_DIGIT_WORDS[w]))
            else:
                return None
        return Fraction(whole) + Fraction(int("".join(digits)),
                                          10 ** len(digits))
    if "oh" in words:
        return None
    n = _words_to_int(words)
    return None if n is None else Fraction(n)


# ── tokens ─────────────────────────────────────────────────────────────────

_ADD, _SUB, _MUL, _DIV, _POW, _SQUARED, _CUBED = (
    "+", "-", "*", "/", "^", "squared", "cubed")
# Canonical spoken word for each operator, for the reply line.
_OP_WORDS = {_ADD: "plus", _SUB: "minus", _MUL: "times", _DIV: "divided by",
             _POW: "to the power of", _SQUARED: "squared", _CUBED: "cubed"}

# Multi-word operator phrases, longest first so "raised to the power of" wins
# over "raised to".
_OP_PHRASES: Tuple[Tuple[Tuple[str, ...], str], ...] = tuple(sorted((
    (("raised", "to", "the", "power", "of"), _POW),
    (("raised", "to", "the", "power"), _POW),
    (("to", "the", "power", "of"), _POW),
    (("to", "the", "power"), _POW),
    (("raised", "to", "the"), _POW),
    (("raised", "to"), _POW),
    (("multiplied", "by"), _MUL),
    (("divided", "by"), _DIV),
    (("times",), _MUL),
    (("x",), _MUL),
    (("*",), _MUL),
    (("over",), _DIV),
    (("/",), _DIV),
    (("plus",), _ADD),
    (("+",), _ADD),
    (("minus",), _SUB),
    (("-",), _SUB),
    (("^",), _POW),
    (("squared",), _SQUARED),
    (("cubed",), _CUBED),
), key=lambda p: -len(p[0])))

_DIGITS_RE = re.compile(r"^\d+(?:\.\d+)?$")
_ORDINAL_DIGITS_RE = re.compile(r"^(\d+)(?:st|nd|rd|th)$")

Token = Union[Fraction, str]


def _prepare(text: str) -> str:
    """Lower-case and space the operator symbols out so they tokenise."""
    t = text.lower()
    t = t.translate(str.maketrans({"×": " x ", "÷": " / ", "−": "-",
                                   "’": "'", "‘": "'"}))
    t = t.replace("**", " ^ ")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)          # 1,000 -> 1000
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " x ", t)          # 12x7 -> 12 x 7
    t = re.sub(r"([+*/^])", r" \1 ", t)
    # A hyphen between two numbers is a minus ("10-4"); a hyphen inside a
    # word ("twenty-one") is a space.
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", t)
    t = re.sub(r"\s*-\s*", " - ", t)
    return re.sub(r"\s+", " ", t).strip()


def _tokenize(words: List[str]) -> Optional[List[Token]]:
    """Numbers and operators, or None when any word is neither."""
    out: List[Token] = []
    i, n = 0, len(words)
    while i < n:
        w = words[i]
        # "(raised) to the 10th (power)" -> ^ 10
        ordinal = False
        for lead in (("raised", "to", "the"), ("to", "the")):
            k = len(lead)
            if tuple(words[i:i + k]) == lead and i + k < n:
                m = _ORDINAL_DIGITS_RE.match(words[i + k])
                if m:
                    out.append(_POW)
                    out.append(Fraction(int(m.group(1))))
                    i += k + 1
                    if i < n and words[i] == "power":
                        i += 1
                    ordinal = True
                    break
        if ordinal:
            continue
        matched = False
        for phrase, op in _OP_PHRASES:
            k = len(phrase)
            if tuple(words[i:i + k]) == phrase:
                out.append(op)
                i += k
                matched = True
                break
        if matched:
            continue
        neg = False
        if w == "negative" and i + 1 < n:
            neg = True
            i += 1
            w = words[i]
        if _DIGITS_RE.match(w):
            val = Fraction(w)
            i += 1
        else:
            j = i
            while j < n and words[j] in _NUMBER_WORDS:
                j += 1
            if j == i:
                return None
            val = _parse_word_number(words[i:j])
            if val is None:
                return None
            i = j
        out.append(-val if neg else val)
    return out


def _fold_signs(tokens: List[Token]) -> Optional[List[Token]]:
    """Turn a '-' that opens the expression or follows another operator into
    the sign of the number after it ("-5 times 3", "10 times -2")."""
    out: List[Token] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        prev_is_value = bool(out) and (isinstance(out[-1], Fraction)
                                       or out[-1] in (_SQUARED, _CUBED))
        if t == _SUB and not prev_is_value:
            if i + 1 < len(tokens) and isinstance(tokens[i + 1], Fraction):
                out.append(-tokens[i + 1])
                i += 2
                continue
            return None
        out.append(t)
        i += 1
    return out


def _well_formed(tokens: List[Token]) -> bool:
    """NUM (OP NUM | POSTFIX)* with at least one operator."""
    if not tokens or not isinstance(tokens[0], Fraction):
        return False
    expect_value = False
    ops = 0
    for t in tokens[1:]:
        if expect_value:
            if not isinstance(t, Fraction):
                return False
            expect_value = False
            continue
        if t in (_SQUARED, _CUBED):
            ops += 1
            continue
        if t in (_ADD, _SUB, _MUL, _DIV, _POW):
            ops += 1
            expect_value = True
            continue
        return False
    return ops > 0 and not expect_value


# ── evaluation ─────────────────────────────────────────────────────────────

class _Undefined(Exception):
    """Division by zero (or 0 to a negative power)."""


class _TooBig(Exception):
    """A result too large to say out loud."""


_MAX_EXPONENT = 1000
# Past this an answer is said as "M times 10 to the power of E", not as
# two dozen digits read one group at a time.
_HUGE = Fraction(10) ** 15         # a non-integer
_HUGE_INT = Fraction(10) ** 21     # an exact integer (seven comma groups)


def _power(base: Fraction, exp: Fraction) -> Fraction:
    if exp.denominator != 1:
        if base < 0:
            raise _TooBig("complex")
        try:
            return Fraction(float(base) ** float(exp))
        except (OverflowError, ValueError):
            raise _TooBig("overflow")
    e = exp.numerator
    if abs(e) > _MAX_EXPONENT:
        raise _TooBig("exponent")
    if base == 0 and e < 0:
        raise _Undefined()
    # Rough size check before computing: digits(base) * e.
    approx = max(len(str(abs(base.numerator))),
                 len(str(base.denominator))) * abs(e)
    if approx > 400:
        raise _TooBig("size")
    return base ** e


def _evaluate(tokens: List[Token]) -> Fraction:
    """Precedence: postfix squared/cubed and ^ (right-assoc) bind tightest,
    then * /, then + -."""
    # 1. postfix powers
    seq: List[Token] = []
    for t in tokens:
        if t in (_SQUARED, _CUBED):
            seq[-1] = _power(seq[-1], Fraction(2 if t == _SQUARED else 3))
        else:
            seq.append(t)
    # 2. ^ right-associative
    while _POW in seq:
        k = len(seq) - 1 - seq[::-1].index(_POW)
        seq[k - 1:k + 2] = [_power(seq[k - 1], seq[k + 1])]
    # 3. * / left to right
    out: List[Token] = [seq[0]]
    i = 1
    while i < len(seq):
        op, val = seq[i], seq[i + 1]
        if op == _MUL:
            out[-1] = out[-1] * val
        elif op == _DIV:
            if val == 0:
                raise _Undefined()
            out[-1] = out[-1] / val
        else:
            out.extend([op, val])
        i += 2
    # 4. + - left to right
    acc = out[0]
    for j in range(1, len(out), 2):
        acc = acc + out[j + 1] if out[j] == _ADD else acc - out[j + 1]
    return acc


# ── formatting ─────────────────────────────────────────────────────────────

def _say_number(v: Fraction) -> Tuple[str, bool]:
    """(spoken digits, exact). Integers exactly (comma-grouped from five
    digits); other values to at most four decimals, exact=False when
    rounded."""
    neg = v < 0
    a = -v if neg else v
    if a >= (_HUGE_INT if a.denominator == 1 else _HUGE):
        # Too long to read out digit by digit: "1.27 times 10 to the power
        # of 30" (exact=False -> "is about").
        e = len(str(int(a))) - 1
        m = float(a / Fraction(10) ** e)
        if m >= 9.995:
            m, e = m / 10, e + 1
        mant = f"{m:.2f}".rstrip("0").rstrip(".")
        exact = Fraction(mant) * Fraction(10) ** e == a
        s = f"{mant} times 10 to the power of {e}"
        return ("negative " + s if neg else s), exact
    if a.denominator == 1:
        n = a.numerator
        s = f"{n:,}" if n >= 10000 else str(n)
        exact = True
    else:
        r = round(a, 4)
        exact = (r == a)
        whole = int(r)
        s = f"{float(r):.4f}".rstrip("0").rstrip(".")
        if whole >= 10000:
            head, _, tail = s.partition(".")
            s = f"{int(head):,}" + (f".{tail}" if tail else "")
        if s in ("0", ""):
            s = "0"
    return ("negative " + s if neg and s != "0" else s), exact


def _say_operand(v: Fraction) -> str:
    return _say_number(v)[0]


def _say_expression(tokens: List[Token]) -> str:
    parts = []
    for t in tokens:
        parts.append(_OP_WORDS[t] if isinstance(t, str) else _say_operand(t))
    return " ".join(parts)


# ── grammar ────────────────────────────────────────────────────────────────

_LEAD_RE = re.compile(
    r"^(?:(?:hey|ok|okay|so|um|uh|well|oh|please|jarvis|sir|quick question)"
    r"\b[\s,]*)+")
_ASK_RE = re.compile(
    r"^(?:(?:can|could|would) you(?: please)? (?:tell me|work out|calculate|"
    r"compute|figure out)|(?:please )?tell me|do you know|"
    r"what(?:'s| is|s)|whats|how much is|how much|calculate|compute|"
    r"work out|figure out|solve|what does|what do|what will|what would)"
    r"\b\s*")
_TAIL_RE = re.compile(
    r"\s*(?:\b(?:equal|equals|make|makes|come to|comes to|give me|give|be|is|"
    r"please|jarvis|sir|exactly|again|for me|then)\b\s*)+$")
_SENT_PUNCT_RE = re.compile(r"[?!.,;:]+(?=\s|$)")


# An UNSPACED "/" or "-" between two bare integers is not reliably arithmetic:
# "9/11", "12/25" (dates), "24/7" (an idiom), "10-4" (a radio code), "2-3" (a
# range). Spoken arithmetic arrives as words ("divided by", "minus"); the
# symbol form is mostly typed, where it is ambiguous. answer() leaves such a
# turn to the LLM — is_arithmetic_request still routes run_python to it — so
# the fast path never says "9 divided by 11 is about 0.8182" to a history
# question. Spaced symbols ("144 / 12") stay arithmetic.
_AMBIGUOUS_SYMBOL_RE = re.compile(r"(?<![\d.,])\d{1,4}[/-]\d{1,4}(?![\d.])")


class MathAnswer(NamedTuple):
    expression: str     # canonical spoken form, "12 times 7"
    value: Optional[Fraction]   # None when undefined
    reply: str          # the finished spoken line


def _core_expression(text: str) -> Optional[str]:
    t = _prepare(text)
    t = _SENT_PUNCT_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    prev = None
    while prev != t:
        prev = t
        t = _LEAD_RE.sub("", t).strip()
        t = _ASK_RE.sub("", t, count=1).strip()
        t = _TAIL_RE.sub("", t).strip()
    return t or None


def answer(text) -> Optional[MathAnswer]:
    """The exact answer to a whole-utterance arithmetic question, or None
    when ``text`` is not one (anything left over that is neither a number
    nor an operator means it is not plain arithmetic, and the turn goes to
    the LLM — which now sees run_python via is_arithmetic_request)."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        if _AMBIGUOUS_SYMBOL_RE.search(text):
            return None
        core = _core_expression(text)
        if not core:
            return None
        tokens = _tokenize(core.split())
        if tokens is None:
            return None
        tokens = _fold_signs(tokens)
        if tokens is None or not _well_formed(tokens):
            return None
        spoken = _say_expression(tokens)
        try:
            value = _evaluate(tokens)
        except _Undefined:
            return MathAnswer(spoken, None,
                              f"{spoken[:1].upper()}{spoken[1:]} is undefined, "
                              f"sir — division by zero has no answer.")
        said, exact = _say_number(value)
        verb = "is" if exact else "is about"
        reply = f"{spoken[:1].upper()}{spoken[1:]} {verb} {said}, sir."
        return MathAnswer(spoken, value, reply)
    except (_TooBig, ValueError, ZeroDivisionError, OverflowError,
            IndexError, TypeError):
        return None
    except Exception:
        return None


# ── routing ────────────────────────────────────────────────────────────────

_NUM_WORD_ALT = "|".join(sorted(set(_UNITS) | set(_TENS) | {"hundred"},
                                key=len, reverse=True))
_NUM_TOKEN = rf"(?:\d+(?:\.\d+)?(?:st|nd|rd|th)?|(?:{_NUM_WORD_ALT})\b)"
_OP_ALT = (r"(?:times|multiplied by|divided by|over|plus|minus|x|\*|/|\+|-|"
           r"\^|(?:raised )?to the power(?: of)?|raised to(?: the)?|to the)")
_ARITH_RE = re.compile(
    rf"(?<![\w.]){_NUM_TOKEN}\s*{_OP_ALT}\s*(?:negative\s+|-\s*)?{_NUM_TOKEN}"
    rf"|(?<![\w.]){_NUM_TOKEN}\s+(?:squared|cubed)\b")


def is_arithmetic_request(text) -> bool:
    """True when the turn holds an operator with a number on BOTH sides
    ("12 times 7", "twelve times seven", "2 to the power of 10", "9 squared")
    — never on an operator word alone ("what times does the store open",
    "three times a day"). Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        return _ARITH_RE.search(_prepare(text)) is not None
    except Exception:
        return False


# ── Follow-up math, subnets and primes (2026-12-11 live daily test) ─────────
# Three questions the brain guessed at, each 2 of 2 times:
#   * "ok add that to 84" right after "15 percent of 84" (12.6) said 168;
#   * "how many usable hosts in a slash 22" said 2,042 (it is 1,022);
#   * "is 1447 a prime number" said "divisible by 7" once (it is prime).
# Each is answered exactly here; core.fast_paths runs them before the LLM.
# "That" / "it" is the last number JARVIS answered (the newest assistant
# line in the conversation); with no clear number there, None - the turn
# goes to the brain as before.

_FU_LEAD_RE = re.compile(
    r"^(?:(?:ok|okay|and|now|so|then|alright|all right|right|jarvis|hey|"
    r"please|um|uh|well|great|cool|thanks|thank you)\b\s*)+")
_FU_ASK_RE = re.compile(
    r"^(?:(?:can|could|would) you(?: please)?(?: now)? |"
    r"what(?:'s| is|s)? |whats |what would (?:that|it) be (?:if you |if i )?|"
    r"how much is |what do (?:i|you) get (?:if (?:you|i) )?|"
    r"(?:now |then )?(?:please )?)")
_FU_TAIL_RE = re.compile(
    r"\s*(?:\b(?:please|sir|jarvis|for me|then|now|again|together)\b\s*)+$")
_NUM_TEXT = r"-?\d[\d,]*(?:\.\d+)?"
_REF = r"(?:that|it|this|the (?:answer|result|number|total))"


def _fu_norm(text: str) -> str:
    t = str(text or "").lower().translate(
        str.maketrans({"’": "'", "‘": "'", "×": " times ", "÷": " over "}))
    t = re.sub(r"[?!,;:]+", " ", t)
    t = re.sub(r"\.(?!\d)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    prev = None
    while prev != t:
        prev = t
        t = _FU_LEAD_RE.sub("", t).strip()
        t = _FU_TAIL_RE.sub("", t).strip()
    return t


def _num(s: str) -> Optional[Fraction]:
    """A number from digits ("1,447", "12.6") or number words ("eighty
    four"). None when it is neither."""
    s = (s or "").strip().replace("$", "")
    if not s:
        return None
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?", s):
        return Fraction(s.replace(",", ""))
    words = re.sub(r"-", " ", s).split()
    neg = bool(words) and words[0] == "negative"
    if neg:
        words = words[1:]
    if not words or any(w not in _NUMBER_WORDS for w in words):
        return None
    v = _parse_word_number(words)
    return (-v if neg and v is not None else v)


_NUMW = r"(?:-?\d[\d,]*(?:\.\d+)?|(?:negative )?[a-z]+(?: [a-z]+){0,5})"
_FU_PATTERNS = (
    (re.compile(rf"^add {_REF} to ({_NUMW})$"), "+", False),
    (re.compile(rf"^add ({_NUMW}) to {_REF}$"), "+", False),
    (re.compile(rf"^{_REF} (?:plus|\+|and) ({_NUMW})$"), "+", False),
    (re.compile(rf"^{_REF} minus ({_NUMW})$"), "-", False),
    (re.compile(rf"^(?:subtract|take|take away) ({_NUMW}) from {_REF}$"),
     "-", False),
    (re.compile(rf"^{_REF} (?:times|x|multiplied by) ({_NUMW})$"), "*", False),
    (re.compile(rf"^multiply {_REF} by ({_NUMW})$"), "*", False),
    (re.compile(rf"^{_REF} (?:divided by|over) ({_NUMW})$"), "/", False),
    (re.compile(rf"^divide {_REF} by ({_NUMW})$"), "/", False),
    (re.compile(rf"^(?:subtract|take) {_REF} from ({_NUMW})$"), "-", True),
    (re.compile(rf"^({_NUMW}) (?:plus|\+) {_REF}$"), "+", True),
    (re.compile(rf"^({_NUMW}) minus {_REF}$"), "-", True),
)
_FU_DOUBLE_RE = re.compile(rf"^(?:double|twice) {_REF}$")
_FU_HALF_RE = re.compile(rf"^(?:halve {_REF}|half (?:of )?{_REF})$")

# The number an answer line gives: after "is" / "equals" / "comes to" ...
# (the LAST such one), else the only number in the line.
_ANSWER_NUM_RE = re.compile(
    r"\b(?:is|are|was|equals|equal to|comes to|come to|makes|gives(?: you)?|"
    r"totals?|be)\s+(?:about |roughly |approximately |exactly |around |"
    r"just over |just under )?(?:negative )?\$?(" + _NUM_TEXT + r")"
    r"|=\s*(" + _NUM_TEXT + r")", re.IGNORECASE)
_ANY_NUM_RE = re.compile(r"(?<![\w.])\$?(" + _NUM_TEXT + r")(?![\w])")
_ACTION_TOKEN_RE = re.compile(r"\[[^\]]*\]")


# A maths reply states an expression: a number, an operator, a number, then
# the answer ("12.6 plus 84 is 96.6", "15 percent of 84 is 12.6", "9 squared
# is 81"). "Volume set to 30 percent" / "Timer set for 10 minutes" do not.
_MATH_OPERAND = (r"(?:\d[\d,]*(?:\.\d+)?|\b(?:"
                 + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
                 + r")\b)")
_MATH_REPLY_RE = re.compile(
    _MATH_OPERAND + r"\s*(?:\b(?:plus|minus|times|multiplied by|divided by|"
    r"over|percent of|per cent of|to the power of|squared|cubed)\b|"
    r"% of|[-+*/x\u00d7\u00f7^])\s*(?:" + _MATH_OPERAND + r")?"
    r"[^!?]{0,30}?\b(?:is|equals|comes to|makes|gives)\b"
    r"|\d\s*=\s*-?\d", re.IGNORECASE)
# The newest reply came from an action (volume, timer, alarm ...): its
# number is a setting, never a maths answer to build on.
_ACTION_RESULT_RE = re.compile(
    r"\b(?:volume|timer|alarm|reminder|brightness|countdown|set to|set for|"
    r"turned (?:it )?(?:up|down)|percent volume)\b", re.IGNORECASE)


def _is_maths_turn(reply: str, owner_line) -> bool:
    """True when JARVIS's reply ``reply`` was itself a maths answer: the
    owner's line before it was arithmetic / percent / a follow-up, or the
    reply states an expression and its result. An action result (volume,
    timer ...) never counts. Never raises."""
    try:
        if _ACTION_RESULT_RE.search(reply or ""):
            return False
        if isinstance(owner_line, str) and owner_line.strip():
            if (is_arithmetic_request(owner_line)
                    or answer(owner_line) is not None
                    or percent_answer(owner_line) is not None
                    or _followup_parts(owner_line) is not None):
                return True
        return bool(_MATH_REPLY_RE.search(reply or ""))
    except Exception:
        return False


def last_answer_number(history) -> Optional[Fraction]:
    """The number JARVIS's newest reply in ``history`` (dicts with role /
    content, oldest first) answered with, or None when that reply has no
    clear one or was not a maths answer (verifier 2026-12-11: "double it"
    after "Volume set to 30 percent" did maths on the volume). Never
    raises."""
    try:
        msgs = list(history or ())
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            owner_line = None
            for j in range(i - 1, -1, -1):
                u = msgs[j]
                if isinstance(u, dict) and u.get("role") == "user":
                    owner_line = str(u.get("content") or "")
                    break
                if isinstance(u, dict) and u.get("role") == "assistant":
                    break
            text = _ACTION_TOKEN_RE.sub(" ", str(m.get("content") or ""))
            if not _is_maths_turn(text, owner_line):
                return None
            hits = [g1 or g2 for g1, g2 in _ANSWER_NUM_RE.findall(text)]
            neg_hits = re.findall(r"\bnegative \$?(" + _NUM_TEXT + r")", text)
            if hits:
                v = _num(hits[-1].rstrip(","))
                if v is not None and hits[-1] in neg_hits:
                    v = -v
                return v
            nums = [n.rstrip(",") for n in _ANY_NUM_RE.findall(text)]
            nums = [n for n in nums if n]
            if len(set(nums)) == 1:
                return _num(nums[0])
            return None
        return None
    except Exception:
        return None


def _reply_for(a: Fraction, op: str, b: Fraction) -> Optional[str]:
    word = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}[op]
    if op == "/" and b == 0:
        return (f"{_say_operand(a)} divided by 0 is undefined, sir - "
                f"division by zero has no answer.")
    v = {"+": a + b, "-": a - b, "*": a * b,
         "/": (a / b) if b else Fraction(0)}[op]
    said, exact = _say_number(v)
    verb = "is" if exact else "is about"
    return f"{_say_operand(a)} {word} {_say_operand(b)} {verb} {said}, sir."


def _followup_parts(text):
    """(op, number, swap) for a follow-up maths line ("add that to 84",
    "double it"), else None. Never raises."""
    try:
        t = _fu_norm(text)
        t = _FU_ASK_RE.sub("", t, count=1).strip()
        if not t or len(t) > 60:
            return None
        if _FU_DOUBLE_RE.match(t):
            return "*", Fraction(2), False
        if _FU_HALF_RE.match(t):
            return "/", Fraction(2), False
        for rx, o, sw in _FU_PATTERNS:
            m = rx.match(t)
            if m:
                n = _num(m.group(1))
                if n is not None:
                    return o, n, sw
        return None
    except Exception:
        return None


def followup_answer(text, history) -> Optional[MathAnswer]:
    """"Add that to 84", "that times 3", "divide it by 2", "double that":
    arithmetic on the last number JARVIS answered (last_answer_number).
    None when ``text`` is no such line or there is no clear last number.
    Never raises."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parts = _followup_parts(text)
        if parts is None:
            return None
        op, n, swap = parts
        last = last_answer_number(history)
        if last is None:
            return None
        a, b = (n, last) if swap else (last, n)
        reply = _reply_for(a, op, b)
        if reply is None:
            return None
        reply = reply[:1].upper() + reply[1:]
        return MathAnswer(f"{_say_operand(a)} {op} {_say_operand(b)}", None,
                          reply)
    except Exception:
        return None


_PERCENT_RE = re.compile(
    rf"^({_NUMW}) (?:percent|per cent|%) of ({_NUMW})$")


def percent_answer(text) -> Optional[MathAnswer]:
    """"What's 15 percent of 84" -> "15 percent of 84 is 12.6, sir." None
    otherwise. Never raises."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        t = _fu_norm(text.replace("%", " percent"))
        t = _FU_ASK_RE.sub("", t, count=1).strip()
        m = _PERCENT_RE.match(t)
        if not m:
            return None
        p, of = _num(m.group(1)), _num(m.group(2))
        if p is None or of is None:
            return None
        v = p * of / 100
        said, exact = _say_number(v)
        verb = "is" if exact else "is about"
        return MathAnswer(f"{_say_operand(p)} percent of {_say_operand(of)}",
                          v, f"{_say_operand(p)} percent of "
                          f"{_say_operand(of)} {verb} {said}, sir.")
    except Exception:
        return None


# Subnets: "how many usable hosts in a slash 22", "hosts in a /24",
# "addresses in a 255.255.252.0 mask". IPv4 only.
_HOSTS_WORD_RE = re.compile(r"\b(?:hosts?|addresses|ips|ip addresses)\b")
_PREFIX_RE = re.compile(
    r"(?:/\s*|\bslash\s+|\bcidr\s+|\bprefix\s+(?:of\s+)?)"
    r"(\d{1,3}|[a-z]+(?:\s[a-z]+)?)\b")
_MASK_RE = re.compile(r"\b(255\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")
_SUBNET_COUNT_ASK_RE = re.compile(
    r"\b(?:how many|number of|usable|how big|size of|count of)\b")
_SUBNET_COMMAND_RE = re.compile(
    r"^(?:(?:hey |ok |okay )?jarvis,? )?(?:please )?(?:can you |could you )?"
    r"(?:scan|list|show|find|ping|map|enumerate|discover|look up|"
    r"search|probe)\b")
# "how many hosts are on MY /24": devices on his network, not a size question.
_SUBNET_OWNED_RE = re.compile(r"\b(?:on|in) (?:my|our)\b")
# A dotted network address in front of the prefix ("<network>/24", "on
# <network> slash 24"): a real network to look at, not a size question.
_DOTTED_CIDR_RE = re.compile(
    r"\b(?!255\.)\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\s*(?:/|slash\b)")


def _mask_prefix(mask: str) -> Optional[int]:
    try:
        parts = [int(p) for p in mask.split(".")]
        if len(parts) != 4 or any(p < 0 or p > 255 for p in parts):
            return None
        bits = "".join(f"{p:08b}" for p in parts)
        if "01" in bits:
            return None
        return bits.count("1")
    except Exception:
        return None


def subnet_answer(text) -> Optional[MathAnswer]:
    """The usable host count of an IPv4 prefix ("/22" -> 1,022), exactly.
    None unless the line asks HOW MANY hosts / addresses (or how big) and
    names one prefix or mask, with no network address in front of it and
    no scan / list command or "on my" network (those reach the brain).
    Never raises."""
    if not isinstance(text, str) or not text.strip() or len(text) > 140:
        return None
    try:
        t = text.lower().replace("’", "'")
        if not _HOSTS_WORD_RE.search(t):
            return None
        # A count question only (verifier 2026-12-11): "scan the hosts on
        # <network>/24" / "list the hosts on the /24" are inventory or scan
        # requests for the brain and its network actions.
        if not _SUBNET_COUNT_ASK_RE.search(t):
            return None
        if (_SUBNET_COMMAND_RE.match(t) or _DOTTED_CIDR_RE.search(t)
                or _SUBNET_OWNED_RE.search(t)):
            return None
        p = None
        m = _MASK_RE.search(t)
        if m:
            p = _mask_prefix(m.group(1))
        else:
            m = _PREFIX_RE.search(t)
            if m:
                v = _num(m.group(1))
                if v is None and " " in m.group(1):
                    v = _num(m.group(1).split()[0])
                if v is not None and v.denominator == 1:
                    p = int(v)
        if p is None or not 0 <= p <= 32:
            return None
        total = 2 ** (32 - p)
        if p == 32:
            usable, why = 1, "a single host route"
        elif p == 31:
            usable, why = 2, "a point-to-point link uses both"
        else:
            usable = total - 2
            why = "the network and broadcast addresses take two"
        reply = (f"A /{p} has {total:,} addresses, so {usable:,} usable "
                 f"host{'s' if usable != 1 else ''}, sir - {why}.")
        return MathAnswer(f"/{p}", Fraction(usable), reply)
    except Exception:
        return None


_PRIME_RE = re.compile(
    rf"^(?:is|is the number|would|will) ({_NUMW}) (?:a )?prime"
    rf"(?: number)?(?: or not)?$")
_PRIME_MAX = 10 ** 12


def _smallest_factor(n: int) -> int:
    """The smallest prime factor of n >= 2 (n itself when prime)."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    i = 5
    while i * i <= n:
        if n % i == 0:
            return i
        if n % (i + 2) == 0:
            return i + 2
        i += 6
    return n


def prime_answer(text) -> Optional[MathAnswer]:
    """"Is 1447 a prime number" -> exact, by trial division (up to 10^12).
    None for anything else. Never raises."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        t = _fu_norm(text)
        m = _PRIME_RE.match(t)
        if not m:
            return None
        v = _num(m.group(1))
        if v is None or v.denominator != 1:
            return None
        n = int(v)
        if abs(n) > _PRIME_MAX:
            return None
        if n < 2:
            return MathAnswer(f"{n} prime", Fraction(0),
                              f"No, sir: {n:,} is not prime - primes start "
                              f"at 2.")
        f = _smallest_factor(n)
        if f == n:
            return MathAnswer(f"{n} prime", Fraction(1),
                              f"Yes, sir, {n:,} is prime.")
        return MathAnswer(f"{n} prime", Fraction(0),
                          f"No, sir: {n:,} is divisible by {f:,} "
                          f"({f:,} times {n // f:,}).")
    except Exception:
        return None
