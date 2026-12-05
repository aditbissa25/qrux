"""Split a pasted question paper into individual questions.

Handles numbering schemes (``1.``, ``1)``, ``(1)``, ``Q1``, ``Q.1``, ``Question 1``,
sub-parts ``(a)``, ``a)``, ``a.`` and roman ``(i)``, ``ii)``, combined ``1(a)``),
"OR" separator lines, marks annotations (``(5 marks)``, ``[10M]``, ``5M``, trailing
``5  CO1  L2`` table columns) and header / instruction lines ("PART A",
"Answer any five", "Max marks: 100", "Time: 3 hrs", ...).

Returns ``[{index, number, text, start, end, marks, context}]`` where ``start``/``end``
are character offsets of the question text in the raw input.

All regular expressions are ASCII-only, so results do not depend on locale settings.
"""
from __future__ import annotations

import re

_F = re.IGNORECASE | re.ASCII
WS = "[ \\t\\f\\v\\r\\u00a0]"

ROMANS = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]
_ROMAN_ALT = "xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i"

OR_RE = re.compile(r"^[(\[]?" + WS + r"*or" + WS + r"*[)\]]?$", _F)

HEADER_RES = [
    re.compile(r"^(part|section)" + WS + r"*[-:]?" + WS + r"*([a-z]|[ivx]+|[0-9]+)\b", _F),
    re.compile(r"^(module|unit|chapter)" + WS + r"*[-:]?" + WS + r"*([ivx]+|[0-9]+)\b", _F),
    re.compile(r"\banswer" + WS + r"+(any|all|the" + WS + r"+following|one|two|three|four|five|six|seven|eight|nine|ten|[0-9]+)\b", _F),
    re.compile(r"\bmax(imum)?\.?" + WS + r"*marks?\b", _F),
    re.compile(r"\btotal" + WS + r"+marks?\b", _F),
    re.compile(r"^(time|duration)\b", _F),
    re.compile(r"\b(time" + WS + r"*(allowed|allotted)?|duration)" + WS + r"*[:\-]?" + WS + r"*[0-9]+(\.[0-9]+)?" + WS + r"*(hrs?|hours?|mins?|minutes?)\b", _F),
    re.compile(r"^(note|notes|instructions?|general" + WS + r"+instructions)\b", _F),
    re.compile(r"\ball" + WS + r"+questions" + WS + r"+(carry|are)\b", _F),
    re.compile(r"\b(missing|suitable)" + WS + r"+data\b", _F),
    re.compile(r"^(usn|roll" + WS + r"*no\.?|reg(istration)?\.?" + WS + r"*no\.?|name|date|course(" + WS + r"+(code|title|name))?|subject(" + WS + r"+code)?|sem(ester)?|branch|department|dept\.?|programme|program|class|faculty|batch|year)" + WS + r"*[:\-]", _F),
    re.compile(r"^(q\.?" + WS + r"*no\.?|qn\.?" + WS + r"*no\.?|sl\.?" + WS + r"*no\.?|questions?)" + WS + r"+(questions?" + WS + r"+)?(marks|co|bl|level|m)\b", _F),
]
HEADER_WEAK_RE = re.compile(
    r"\b(question" + WS + r"+paper|examination|exam|semester" + WS + r"+end|internal" + WS + r"+assessment|university|institute|college|department" + WS + r"+of)\b", _F)

# numbering prefixes
Q_MAIN_RE = re.compile(r"^q(?:uestion)?" + WS + r"*(?:no\.?)?" + WS + r"*[.\-]?" + WS + r"*([0-9]+)" + WS + r"*[.):\-]?" + WS + r"*", _F)
NUM_MAIN_RE = re.compile(r"^\(?([0-9]{1,3})(?:" + WS + r"*[.)]|(?=" + WS + r"*\((?:[a-z]|" + _ROMAN_ALT + r")\)))(?![0-9])" + WS + r"*", _F)
PAREN_SUB_RE = re.compile(r"^\((" + _ROMAN_ALT + r"|[a-z])\)" + WS + r"*", _F)
PLAIN_SUB_RE = re.compile(r"^(" + _ROMAN_ALT + r"|[a-z])[.)]" + WS + r"+", _F)
BULLET_RE = re.compile(r"^[-*•●▪‣]" + WS + r"+")

INLINE_SPLIT_RE = re.compile(
    r"(?<=[.?!])" + WS + r"+(?=(?:q" + WS + r"*\.?" + WS + r"*)?[0-9]{1,3}" + WS + r"*[.)]" + WS + r"|\((?:[a-h]|" + _ROMAN_ALT + r")\)" + WS + r")", _F)

_NUM = r"([0-9]+(?:\.[0-9]+)?)"
_COLTOK = r"(?:co" + WS + r"*-?" + WS + r"*[0-9]+|btl" + WS + r"*-?" + WS + r"*[0-9]|l" + WS + r"*-?" + WS + r"*[0-9]|k[0-9]|po" + WS + r"*[0-9]+)"
MARK_RES = [
    # "... 5  CO1  L2" (number followed by CO / level columns)
    re.compile(WS + r"+" + _NUM + r"(?:" + WS + r"+" + _COLTOK + r")+" + WS + r"*$", _F),
    # "...<tab>5" or "...   5" (table column)
    re.compile(r"(?:\t|" + WS + r"{2,})" + _NUM + r"(?:" + WS + r"+" + _COLTOK + r")*" + WS + r"*$", _F),
    # "(5 marks)" "[10M]" "(2 pts)."
    re.compile(WS + r"*[(\[]" + WS + r"*" + _NUM + WS + r"*(?:marks?|m|pts?|points?)" + WS + r"*[)\]]" + WS + r"*\.?" + WS + r"*$", _F),
    # "? (5)"  "[10]" right after sentence punctuation
    re.compile(r"(?<=[.?!])" + WS + r"*[(\[]" + WS + r"*" + _NUM + WS + r"*[)\]]" + WS + r"*$", _F),
    # "5 marks" / "5 Marks."
    re.compile(WS + r"+" + _NUM + WS + r"*marks?\.?" + WS + r"*$", _F),
    # "5M" (upper-case M only; lower-case m is metres)
    re.compile(WS + r"+" + _NUM + WS + r"*M\.?" + WS + r"*$", re.ASCII),
]

STEM_RE = re.compile(r"(:" + WS + r"*$)|^(consider|given|suppose|assume|refer|read|study|for" + WS + r"+the" + WS + r"+following|with" + WS + r"+reference)\b", _F)

_SPACE_RE = re.compile(WS + r"+|\n+")
_ALPHA_RE = re.compile(r"[A-Za-z]")


def _norm(s):
    return " ".join(x for x in _SPACE_RE.split(s) if x)


def _is_header(s):
    if "?" in s:
        return False  # a question mark almost always means a question
    for rx in HEADER_RES:
        if rx.search(s):
            return True
    words = [w for w in s.split(" ") if w]
    if HEADER_WEAK_RE.search(s) and len(words) <= 12:
        return True
    letters = _ALPHA_RE.findall(s)
    if (len(letters) >= 3 and len(words) <= 8 and all(c.isupper() for c in letters)
            and not s.endswith(".")):
        return True
    return False


def _logical_lines(raw):
    """Split raw text into (start, end) spans of non-empty logical lines."""
    spans = []
    pos = 0
    n = len(raw)
    while pos <= n:
        nl = raw.find("\n", pos)
        if nl < 0:
            nl = n
        line = raw[pos:nl]
        # inline splits
        cuts = [0]
        for m in INLINE_SPLIT_RE.finditer(line):
            cuts.append(m.end())
        cuts.append(len(line))
        for a, b in zip(cuts, cuts[1:]):
            seg = line[a:b]
            # trim
            ls = len(seg) - len(seg.lstrip(" \t\f\v\r "))
            rs = len(seg.rstrip(" \t\f\v\r "))
            if rs > ls:
                spans.append((pos + a + ls, pos + a + rs))
        pos = nl + 1
    return spans


def _strip_marks(text):
    """Remove trailing marks annotations.  Returns (new_length, marks or None)."""
    marks = None
    s = text
    changed = True
    while changed:
        changed = False
        for rx in MARK_RES:
            m = rx.search(s)
            if m and m.start() > 0:
                if marks is None:
                    marks = float(m.group(1))
                s = s[: m.start()]
                changed = True
                break
    return len(s), marks


def _is_roman_here(tag, ctx):
    """Decide whether a sub-label like 'i' / 'v' / 'x' is a roman numeral or a letter."""
    if tag not in ROMANS:
        return False
    if len(tag) > 1:
        return True
    if ctx is not None and len(ctx) == 1 and ord(tag) == ord(ctx) + 1:
        return False  # (h) -> (i) continues a lettered list
    return True


def _parse_prefix(s, cur_sub):
    """Parse a numbering prefix.  Returns (main, sub, roman, consumed_chars) or None."""
    main = sub = roman = None
    i = 0
    m = Q_MAIN_RE.match(s)
    if not m:
        m = NUM_MAIN_RE.match(s)
    if m:
        main = m.group(1)
        i = m.end()
    ctx = None if main is not None else cur_sub
    rest = s[i:]
    m = PAREN_SUB_RE.match(rest) or PLAIN_SUB_RE.match(rest)
    if m:
        tag = m.group(1).lower()
        if _is_roman_here(tag, ctx):
            roman = tag
        else:
            sub = tag
        i += m.end()
        rest = s[i:]
        if sub is not None:
            m = PAREN_SUB_RE.match(rest) or PLAIN_SUB_RE.match(rest)
            if m and m.group(1).lower() in ROMANS:
                roman = m.group(1).lower()
                i += m.end()
    if main is None and sub is None and roman is None:
        return None
    return main, sub, roman, i


def segment_paper(raw):
    raw = raw or ""
    spans = _logical_lines(raw)
    lines = []
    has_numbering = False
    cur_sub_scan = None
    for (a, b) in spans:
        s = raw[a:b]
        kind = "text"
        info = None
        if OR_RE.match(s):
            kind = "or"
        else:
            pre = _parse_prefix(s, cur_sub_scan)
            if pre is not None:
                kind = "num"
                info = pre
                has_numbering = True
                if pre[0] is not None:
                    cur_sub_scan = None
                if pre[1] is not None:
                    cur_sub_scan = pre[1]
            else:
                bm = BULLET_RE.match(s)
                if bm:
                    kind = "bullet"
                    info = bm.end()
                elif _is_header(s):
                    kind = "header"
        lines.append((kind, a, b, info))

    items = []
    cur = None  # dict(number, spans, context)
    cur_main = None
    cur_sub = None
    stems = {}  # main number -> stem text

    def finish():
        nonlocal cur
        if cur is None:
            return
        if cur["spans"]:
            start = cur["spans"][0][0]
            end = cur["spans"][-1][1]
            body = raw[start:end]
            new_len, marks = _strip_marks(body)
            end = start + new_len
            text = _norm(raw[start:end])
            if text and _ALPHA_RE.search(text):
                items.append({
                    "number": cur["number"],
                    "text": text,
                    "start": start,
                    "end": end,
                    "marks": marks,
                    "context": cur.get("context"),
                    "_main": cur.get("main"),
                    "_has_sub": cur.get("has_sub"),
                })
        cur = None

    for kind, a, b, info in lines:
        if kind in ("header", "or"):
            finish()
            continue
        if kind == "num":
            main, sub, roman, used = info
            if main is not None:
                cur_main = main
                cur_sub = None
            if sub is not None:
                cur_sub = sub
            number = cur_main if cur_main is not None else ""
            if cur_sub is not None and (sub is not None or roman is not None):
                number += "(" + cur_sub + ")"
            if roman is not None:
                number += "(" + roman + ")"
            finish()
            # a sub-part turns an open main line that only sets context ("Answer the
            # following:", "Consider the relation R ...") into a stem shared by its parts
            if (sub is not None or roman is not None) and main is None and items \
                    and items[-1]["_main"] == cur_main and not items[-1]["_has_sub"] \
                    and items[-1]["number"] == cur_main and cur_main not in stems:
                last = items[-1]["text"]
                if STEM_RE.search(last) or _is_header(last):
                    items.pop()
                    stems[cur_main] = None if _is_header(last) else last
            ta = a + used
            cur = {"number": number, "spans": [], "main": cur_main,
                   "has_sub": sub is not None or roman is not None,
                   "context": stems.get(cur_main) if (sub is not None or roman is not None) else None}
            if ta < b:
                cur["spans"].append((ta, b))
            continue
        if kind == "bullet":
            finish()
            cur = {"number": "", "spans": [(a + info, b)], "main": None, "has_sub": False, "context": None}
            continue
        # plain text line
        if cur is not None and (has_numbering or not cur["spans"]):
            cur["spans"].append((a, b))
            continue
        if has_numbering and cur is None:
            continue  # preamble before the first numbered question
        finish()
        cur = {"number": "", "spans": [(a, b)], "main": None, "has_sub": False, "context": None}
    finish()

    out = []
    for k, it in enumerate(items):
        number = it["number"] or str(k + 1)
        out.append({
            "index": k,
            "number": number,
            "text": it["text"],
            "start": it["start"],
            "end": it["end"],
            "marks": it["marks"],
            "context": it["context"],
        })
    return out
