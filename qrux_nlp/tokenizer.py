"""Rule-based tokenizer producing UD / Penn-Treebank style tokens with character offsets.

Algorithm (the same one spaCy popularised):

1. Split the text into whitespace-separated *chunks* (an explicit whitespace set, so the
   behaviour does not depend on the platform's Unicode tables).
2. For each chunk repeat until it is consumed:
     a. if the whole chunk is *protected* (URL, e-mail, number, date, time, phone number,
        abbreviation such as ``e.g.`` / ``Dr.`` / ``U.S.``, emoticon, punctuation run,
        stand-alone clitic) emit it as one token;
     b. if it is a *special case* (``cannot`` -> ``can not``, ``gonna`` -> ``gon na``)
        emit the listed pieces;
     c. if it starts with an opening punctuation mark (``( [ " ' $`` ...) emit that prefix;
     d. if it ends with a closing punctuation mark (``) ] " , . ; : ! ? %`` ...) or a
        clitic (``n't 's 're 'll 've 'd 'm``) remember it as a suffix;
     e. otherwise split *infixes* inside the remaining core: number+unit (``5kg``),
        hyphens between letters (``state-of-the-art``; but derivational prefixes such
        as ``non-``, ``re-``, ``co-`` stay attached, as in UD), slashes between words
        (``and/or``), dashes, brackets, commas between letters, ellipses.
3. Suffixes are emitted in reverse order of removal.

Offsets are Unicode code-point indices: ``text[start:end] == token``.
Only ASCII-explicit regular expressions are used (no ``\\w``/``\\d``/``\\s``), and letter
tests use the Unicode "Letter" category in both languages, so the two engines agree.
"""

from __future__ import annotations

import re

def _cp(*codes):
    return "".join(chr(c) for c in codes)


# Whitespace characters that separate chunks (explicit code points):
# ASCII space/tab/newlines, NEL, NBSP, Ogham space, U+2000..U+200B, line/paragraph
# separators, narrow NBSP, medium math space, ideographic space, BOM.
WHITESPACE = frozenset(" \t\n\r\f\v" + _cp(0x85, 0xA0, 0x1680, *range(0x2000, 0x200C),
                                           0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF))
# Typographic punctuation (by code point): curly quotes, guillemets, dashes, ellipsis ...
LDQUO, LSQUO, RDQUO, RSQUO = 0x201C, 0x2018, 0x201D, 0x2019
LAQUO, RAQUO, BDQUO, SBQUO = 0x00AB, 0x00BB, 0x201E, 0x201A
EMDASH, ENDASH, ELLIPSIS, BULLET, MIDDOT = 0x2014, 0x2013, 0x2026, 0x2022, 0x00B7
POUND, EURO, YEN, RUPEE, IEXCL, IQUEST = 0x00A3, 0x20AC, 0x00A5, 0x20B9, 0x00A1, 0x00BF

# Characters split off the start of a chunk.
OPEN_PUNCT = frozenset("([{<\"'`$*~" + _cp(LDQUO, LSQUO, LAQUO, BDQUO, SBQUO, POUND, EURO, YEN,
                                            RUPEE, BULLET, MIDDOT, IEXCL, IQUEST, EMDASH, ENDASH))
# Characters split off the end of a chunk.
CLOSE_PUNCT = frozenset(")]}>\"',;:!?.%*" + _cp(RDQUO, RSQUO, RAQUO, ELLIPSIS, BULLET, EMDASH, ENDASH))
# Brackets are split everywhere (also inside a chunk: ``O(n`` -> ``O ( n``).
BRACKETS = frozenset("()[]{}")
# Punctuation characters whose runs form a single token (``...``, ``!!``, ``--``).
RUN_PUNCT = frozenset(".!?-*_=~#`'+<>$")
DASHES = frozenset(_cp(EMDASH, ENDASH))

# Clitics split off the end of a word (compared after ASCII lower-casing and
# normalising the curly apostrophe).
CLITICS = ("n't", "'s", "'re", "'ll", "'ve", "'d", "'m")
STANDALONE_CLITICS = frozenset(["'s", "'re", "'ll", "'ve", "'d", "'m", "n't", "'em", "'"])

# Whole-chunk special cases: chunk (ASCII lower-cased) -> split positions.
SPECIAL_SPLITS = {
    "cannot": (3,),
    "gonna": (3,),
    "gotta": (3,),
    "wanna": (3,),
    "lemme": (3,),
    "gimme": (3,),
}

# Derivational prefixes that UD keeps attached with a hyphen (non-linear, re-enter ...).
HYPHEN_PREFIXES = frozenset([
    "anti", "co", "counter", "cross", "e", "ex", "inter", "intra", "mid", "mini", "multi",
    "neo", "non", "over", "post", "pre", "pro", "re", "semi", "sub", "super", "trans",
    "ultra", "un", "bi", "tri", "de", "micro", "macro", "meta", "pseudo", "quasi",
])

# Abbreviations that keep their final period (case-sensitive).
ABBREVIATIONS = frozenset([
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Mt.", "Ft.", "Jr.", "Sr.", "Rev.",
    "Gen.", "Gov.", "Sen.", "Rep.", "Lt.", "Col.", "Capt.", "Sgt.", "Inc.", "Co.",
    "Corp.", "Ltd.", "Bros.", "Ave.", "Blvd.", "Rd.", "vs.", "etc.", "Etc.", "al.",
    "cf.", "approx.", "Approx.", "esp.", "Esp.", "fig.", "Fig.", "figs.", "Figs.",
    "eq.", "Eq.", "eqn.", "Eqn.", "vol.", "Vol.", "pp.", "ed.", "Ed.", "eds.",
    "c.", "ca.", "ch.", "Ch.", "sec.", "Sec.", "max.", "min.", "dept.", "Dept.", "univ.",
    "Univ.", "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.", "Sept.",
    "Oct.", "Nov.", "Dec.", "Mon.", "Tue.", "Tues.", "Wed.", "Thu.", "Thur.", "Thurs.",
    "Fri.", "Sat.", "Sun.", "Calif.", "Mass.", "Wash.", "Va.", "Fla.", "Ill.",
    "Attn.", "attn.", "ext.", "Ext.", "yr.", "yrs.", "hr.", "hrs.", "mins.", "sq.",
    "ft.", "lb.", "lbs.", "oz.", "Ph.D.", "M.Sc.", "B.Sc.", "B.Tech.", "M.Tech.",
    "viz.", "resp.", "Resp.", "et.", "Ex.", "ex.",
])

# Units split from a preceding number (``5kg`` -> ``5 kg``); case-sensitive.
UNITS = frozenset([
    "am", "pm", "AM", "PM", "a.m.", "p.m.",
    "kg", "g", "mg", "km", "m", "cm", "mm", "nm", "um", "ft", "in", "mi", "yd",
    "lb", "lbs", "oz", "l", "L", "ml", "mL",
    "k", "K", "M", "B", "bn", "MM",
    "KB", "MB", "GB", "TB", "PB", "Kb", "Mb", "Gb", "kB", "kb",
    "bps", "kbps", "Kbps", "Mbps", "Gbps",
    "Hz", "kHz", "KHz", "MHz", "GHz",
    "ms", "ns", "us", "sec", "secs", "min", "mins", "hr", "hrs", "h",
    "V", "mV", "kV", "W", "kW", "MW", "mA", "J", "kJ", "N", "Pa", "kPa",
    "mph", "kmph", "kph", "rpm", "dB", "C", "F",
])

_RE = {
    # http://..., www.... ; last char must not be sentence punctuation
    "url": re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|www\.).*[A-Za-z0-9/#=&_~-]$"),
    "domain": re.compile(
        r"^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|edu|gov|io|in|ac|uk|co|ai|info|biz|us|de|ly)"
        r"(?:/.*[A-Za-z0-9/#=&_~-])?$"
    ),
    "email": re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$"),
    # 3.14  1,000,000  .5  -5  2.0.1
    "number": re.compile(r"^(?:[0-9]+(?:[.,][0-9]+)*|\.[0-9]+)$"),
    # 11/28/2000  1/2
    "date": re.compile(r"^[0-9]+(?:/[0-9]+)+$"),
    # 10:30  10:30:15
    "time": re.compile(r"^[0-9]{1,2}(?::[0-9]{2}){1,2}$"),
    # 713-345-1234  345-1234
    "phone": re.compile(r"^(?:[0-9]{3}-)?[0-9]{3}-[0-9]{4}$"),
    # U.S.  e.g.  i.e.  a.m.  Ph.D.  (letters with periods)
    "abbrev": re.compile(r"^[A-Za-z]{1,2}\.(?:[A-Za-z]{1,2}\.)+$"),
    # single initial: A.  J.
    "initial": re.compile(r"^[A-Z]\.$"),
    "emoticon": re.compile(r"^(?::-?\)|:-?\(|;-?\)|:-?D|:-?P|:-?p|=\)|\^_\^|<3|:/|:'\()$"),
    # a run of one repeated punctuation character: ... !!! -- ''
    "punct_run": re.compile(r"^([.!?*_=~#`'+<>$-])\1*$"),
    # number followed by letters (candidate unit split)
    "num_unit": re.compile(r"^([0-9]+(?:[.,][0-9]+)?)([A-Za-z]+(?:\.[A-Za-z]\.)?)$"),
}


def _ascii_lower(s: str) -> str:
    """Lower-case ASCII letters only."""
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def _norm_apos(s: str) -> str:
    return s.replace(chr(RSQUO), "'")


def is_letter(ch: str) -> bool:
    """Unicode general category L* (Lu, Ll, Lt, Lm, Lo)."""
    return ch.isalpha()


def is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def is_alnum(ch: str) -> bool:
    return is_digit(ch) or is_letter(ch)


def _protected(s: str) -> bool:
    if len(s) == 1:
        return True
    if s in ABBREVIATIONS:
        return True
    if _ascii_lower(_norm_apos(s)) in STANDALONE_CLITICS:
        return True
    for key in ("number", "date", "time", "phone", "abbrev", "initial", "emoticon",
                "punct_run", "email", "url", "domain"):
        if _RE[key].search(s):
            return True
    return False


def _prefix_len(s: str) -> int:
    c = s[0]
    if c in OPEN_PUNCT or c == "-":
        n = 1
        if c in RUN_PUNCT:
            while n < len(s) and s[n] == c:
                n += 1
        return n
    if c == "." and len(s) > 1 and s[1] == ".":
        n = 1
        while n < len(s) and s[n] == ".":
            n += 1
        return n
    return 0


def _suffix_len(s: str) -> int:
    n = len(s)
    low = _ascii_lower(_norm_apos(s))
    # clitics: don't -> do n't ; John's -> John 's ; I'm -> I 'm
    if n > 3 and low.endswith("n't") and is_letter(s[n - 4]):
        return 3
    for cl in CLITICS[1:]:
        k = len(cl)
        if n > k and low.endswith(cl) and is_alnum(s[n - k - 1]):
            return k
    c = s[n - 1]
    if c in CLOSE_PUNCT:
        k = 1
        if c in RUN_PUNCT:
            while k < n and s[n - 1 - k] == c:
                k += 1
        return k
    return 0


def _split_infix(text: str, a: int, b: int, out: list) -> None:
    """Split the core ``text[a:b]`` (no prefix/suffix punctuation left) at infixes."""
    s = text[a:b]
    m = _RE["num_unit"].search(s)
    if m and m.group(2) in UNITS:
        k = len(m.group(1))
        out.append((a, a + k))
        out.append((a + k, b))
        return
    cuts = []  # list of (start, end) separator spans inside the core
    i = a
    first_hyphen = True
    while i < b:
        c = text[i]
        if c in BRACKETS or c in DASHES:
            cuts.append((i, i + 1))
            i += 1
            continue
        if c == "-" and i + 1 < b and text[i + 1] == "-":
            j = i
            while j < b and text[j] == "-":
                j += 1
            cuts.append((i, j))
            i = j
            continue
        if c == "." and i + 2 < b and text[i + 1] == "." and text[i + 2] == ".":
            j = i
            while j < b and text[j] == ".":
                j += 1
            cuts.append((i, j))
            i = j
            continue
        if i > a and i + 1 < b:
            prev, nxt = text[i - 1], text[i + 1]
            if c == "-" and is_alnum(prev) and is_alnum(nxt) and not (is_digit(prev) and is_digit(nxt)):
                keep = False
                if first_hyphen:
                    # start of the current word part
                    ws = a
                    for (cs, ce) in cuts:
                        ws = ce
                    if _ascii_lower(text[ws:i]) in HYPHEN_PREFIXES:
                        keep = True
                first_hyphen = False
                if not keep:
                    cuts.append((i, i + 1))
                i += 1
                continue
            if c == "-" and is_digit(prev) and is_digit(nxt):
                # numeric range 1990-2000 (phone numbers are protected earlier)
                cuts.append((i, i + 1))
                i += 1
                continue
            if c == "/" and (is_letter(prev) or is_letter(nxt)) and is_alnum(prev) and is_alnum(nxt):
                cuts.append((i, i + 1))
                i += 1
                continue
            if c in ",;!?" and is_letter(prev) and is_letter(nxt):
                cuts.append((i, i + 1))
                i += 1
                continue
        i += 1
    p = a
    for (cs, ce) in cuts:
        if cs > p:
            out.append((p, cs))
        out.append((cs, ce))
        p = ce
    if p < b:
        out.append((p, b))


def _split_chunk(text: str, a: int, b: int, out: list, last: bool = False) -> None:
    """Split one whitespace-free chunk ``text[a:b]``; ``last`` marks the final chunk
    of the text, where an abbreviation's period doubles as the sentence-final
    period and is split off (UD convention: ``... in the U.S.`` -> ``U.S`` ``.``)."""
    suffixes = []
    end = b
    while a < b:
        s = text[a:b]
        if _protected(s):
            if last and b == end and b - a >= 2 and s[-1] == "." and s[-2] != "." and is_letter(s[-2]):
                out.append((a, b - 1))
                out.append((b - 1, b))
            else:
                out.append((a, b))
            a = b
            break
        split = SPECIAL_SPLITS.get(_ascii_lower(s))
        if split is not None:
            p = a
            for k in split:
                out.append((p, a + k))
                p = a + k
            out.append((p, b))
            a = b
            break
        n = _prefix_len(s)
        if n:
            out.append((a, a + n))
            a += n
            continue
        n = _suffix_len(s)
        if n:
            suffixes.append((b - n, b))
            b -= n
            continue
        _split_infix(text, a, b, out)
        a = b
        break
    for span in reversed(suffixes):
        out.append(span)


def tokenize_spans(text: str) -> list:
    """Return a list of (start, end) code-point offsets."""
    out = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] in WHITESPACE:
            i += 1
            continue
        j = i
        while j < n and text[j] not in WHITESPACE:
            j += 1
        k = j
        while k < n and text[k] in WHITESPACE:
            k += 1
        _split_chunk(text, i, j, out, k == n)
        i = j
    return out


def tokenize(text: str) -> list:
    """Tokenize ``text`` -> ``[{"text", "start", "end"}]`` (offsets in code points)."""
    return [{"text": text[s:e], "start": s, "end": e} for (s, e) in tokenize_spans(text)]


__all__ = ["tokenize", "tokenize_spans"]
