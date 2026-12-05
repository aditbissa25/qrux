"""Question CFG: grammar compiler + Earley chart parser.

The grammar format is documented at the top of ``qrux_nlp/grammar/question.cfg``.
Summary:

    %start ROOT                        start symbol (default: LHS of the first production)
    @CLASS = lemma | lemma | ...       lemma class (terminal set), referenced as @CLASS
    LHS -> rhs ... | rhs ... {label}   production(s); `{label}` annotates an alternative
        | rhs ...                      continuation line (more alternatives for the LHS above)

RHS symbols
    NAME        nonterminal            'lemma'   token whose lemma or lower-cased text equals it
    @CLASS      lemma class            <TAG>     token whose XPOS or UPOS equals TAG
    <TAG*>      XPOS/UPOS prefix       <ANY>     any token
    <WORD>      any token except sentence-final punctuation (. ? !)
    ( ... )     grouping, may contain `|`;   X?  X*  X+   EBNF operators

EBNF operators and groups are compiled into hidden helper nonterminals whose nodes
are spliced out of the returned parse tree.

The parser is a standard Earley recogniser (with the Aycock-Horspool treatment of
nullable nonterminals).  The returned tree is the *first* complete parse in a
deterministic order: productions are tried in file order and, for every child, longer
spans are tried before shorter ones.  The category of a parse is taken from the
outermost category-annotated productions in the tree; if several outermost annotated
frames exist (compound questions) the one with the highest Bloom level wins
(annotation guideline rule 6).


"""
from __future__ import annotations

import re

LABELS = ["definition", "explanation", "comparison", "application"]
# rule 6 ordering: definition < explanation < application < comparison
BLOOM_RANK = {"definition": 0, "explanation": 1, "application": 2, "comparison": 3}

_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<arrow>->)"
    r"|(?P<bar>\|)"
    r"|(?P<lp>\()"
    r"|(?P<rp>\))"
    r"|(?P<op>[?*+])"
    r"|(?P<cat>\{[^}]*\})"
    r"|(?P<lit>'[^']*'|\"[^\"]*\")"
    r"|(?P<cls>@[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<pos><[^<>\s]+>)"
    r"|(?P<nt>[A-Za-z_][A-Za-z0-9_]*)"
    r")"
)
_NT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FINAL_PUNCT_RE = re.compile(r"^[.?!]+$")


class GrammarError(Exception):
    def __init__(self, errors):
        super().__init__("; ".join(f"line {e['line']}: {e['message']}" for e in errors))
        self.errors = errors


def _lex_rhs(text, line_no, errors):
    """Tokenise the right-hand side text of a production."""
    toks = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            errors.append({"line": line_no, "message": f"unexpected character {text[pos]!r}"})
            return None
        kind = m.lastgroup
        val = m.group(kind)
        toks.append((kind, val))
        pos = m.end()
    return toks


class _RhsParser:
    """Recursive-descent parser for RHS expressions -> AST.

    alt   := seq ('|' seq)*
    seq   := item* [cat]
    item  := atom op*
    atom  := '(' alt ')' | terminal | nonterminal
    AST nodes: ('alt', [seq...]) ; seq = {'items': [...], 'cat': str|None}
               ('sym', symbol) ; ('opt'|'star'|'plus', node) ; ('group', alt)
    """

    def __init__(self, toks, line_no, errors):
        self.toks = toks
        self.i = 0
        self.line = line_no
        self.errors = errors

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def err(self, msg):
        self.errors.append({"line": self.line, "message": msg})

    def parse_alt(self, top):
        seqs = [self.parse_seq(top)]
        while self.peek()[0] == "bar":
            self.i += 1
            seqs.append(self.parse_seq(top))
        return seqs

    def parse_seq(self, top):
        items = []
        cat = None
        while True:
            kind, val = self.peek()
            if kind is None or kind in ("bar", "rp"):
                break
            if kind == "cat":
                self.i += 1
                c = val[1:-1].strip()
                if not top:
                    self.err("category annotation {…} is only allowed at the end of a top-level alternative")
                elif c not in LABELS:
                    self.err(f"unknown category {{{c}}} (expected one of {', '.join(LABELS)})")
                else:
                    cat = c
                k2, _ = self.peek()
                if k2 is not None and k2 != "bar":
                    self.err("category annotation must be the last element of an alternative")
                break
            item = self.parse_item()
            if item is None:
                return {"items": items, "cat": cat}
            items.append(item)
        return {"items": items, "cat": cat}

    def parse_item(self):
        atom = self.parse_atom()
        if atom is None:
            return None
        while self.peek()[0] == "op":
            op = self.peek()[1]
            self.i += 1
            atom = ({"?": "opt", "*": "star", "+": "plus"}[op], atom)
        return atom

    def parse_atom(self):
        kind, val = self.peek()
        if kind == "lp":
            self.i += 1
            alts = self.parse_alt(False)
            if self.peek()[0] != "rp":
                self.err("missing ')'")
                return None
            self.i += 1
            return ("group", alts)
        if kind == "lit":
            self.i += 1
            lit = val[1:-1].strip().lower()
            if not lit:
                self.err("empty literal")
                return None
            return ("sym", ("L", lit))
        if kind == "cls":
            self.i += 1
            return ("sym", ("C", val[1:]))
        if kind == "pos":
            self.i += 1
            tag = val[1:-1]
            if tag == "ANY":
                return ("sym", ("A",))
            if tag == "WORD":
                return ("sym", ("W",))
            if tag.endswith("*") and len(tag) > 1:
                return ("sym", ("P", tag[:-1], True))
            return ("sym", ("P", tag, False))
        if kind == "nt":
            self.i += 1
            return ("sym", ("N", val))
        if kind == "op":
            self.err(f"operator '{val}' must follow a symbol")
        elif kind == "rp":
            self.err("unbalanced ')'")
        elif kind == "arrow":
            self.err("unexpected '->' (one production per line; use '|' for alternatives)")
        else:
            self.err(f"unexpected token {val!r}")
        self.i += 1
        return None


def sym_text(sym):
    k = sym[0]
    if k == "N":
        return sym[1]
    if k == "L":
        return "'" + sym[1] + "'"
    if k == "C":
        return "@" + sym[1]
    if k == "P":
        return "<" + sym[1] + ("*" if sym[2] else "") + ">"
    if k == "A":
        return "<ANY>"
    return "<WORD>"


def _ast_text(node):
    kind = node[0]
    if kind == "sym":
        return sym_text(node[1])
    if kind == "group":
        return "(" + " | ".join(" ".join(_ast_text(x) for x in s["items"]) for s in node[1]) + ")"
    inner = _ast_text(node[1])
    return inner + {"opt": "?", "star": "*", "plus": "+"}[kind]


class Rule:
    __slots__ = ("lhs", "rhs", "category", "text", "line", "hidden", "index")

    def __init__(self, lhs, rhs, category, text, line, hidden, index):
        self.lhs = lhs
        self.rhs = rhs
        self.category = category
        self.text = text
        self.line = line
        self.hidden = hidden
        self.index = index


class Grammar:
    """A compiled grammar.  Use :func:`compile_grammar`."""

    def __init__(self):
        self.source = ""
        self.rules = []
        self.start = None
        self.classes = {}
        self.by_lhs = {}
        self.nullable = set()
        self.visible_rules = 0
        self.visible_nonterminals = 0
        self._hid = 0

    # -- construction helpers -------------------------------------------------
    def _new_hidden(self, base):
        self._hid += 1
        return f"{base}~{self._hid}"

    def _add_rule(self, lhs, rhs, cat, text, line, hidden):
        r = Rule(lhs, tuple(rhs), cat, text, line, hidden, len(self.rules))
        self.rules.append(r)
        self.by_lhs.setdefault(lhs, []).append(r.index)
        return r

    def _lower_items(self, lhs, items, line):
        """Turn a list of AST items into a flat symbol list, creating hidden rules."""
        out = []
        for it in items:
            out.append(self._lower_node(lhs, it, line))
        return out

    def _lower_node(self, lhs, node, line):
        kind = node[0]
        if kind == "sym":
            return node[1]
        if kind == "group":
            alts = node[1]
            if len(alts) == 1 and len(alts[0]["items"]) == 1:
                return self._lower_node(lhs, alts[0]["items"][0], line)
            h = self._new_hidden(lhs)
            for s in alts:
                self._add_rule(h, self._lower_items(lhs, s["items"], line), None, "", line, True)
            return ("N", h)
        inner = self._lower_node(lhs, node[1], line)
        h = self._new_hidden(lhs)
        if kind == "opt":
            self._add_rule(h, [inner], None, "", line, True)
            self._add_rule(h, [], None, "", line, True)
        elif kind == "star":
            self._add_rule(h, [inner, ("N", h)], None, "", line, True)
            self._add_rule(h, [], None, "", line, True)
        else:  # plus
            self._add_rule(h, [inner, ("N", h)], None, "", line, True)
            self._add_rule(h, [inner], None, "", line, True)
        return ("N", h)


def compile_grammar(text):
    """Compile grammar source text.

    Returns ``(grammar, errors)``; ``grammar`` is ``None`` when there are errors.
    Each error is ``{"line": int, "message": str}`` (1-based line numbers).
    """
    errors = []
    g = Grammar()
    g.source = text
    lines = text.split("\n")
    # 1) group physical lines into logical statements (continuations start with '|')
    stmts = []  # (kind, line_no, head, body)
    for idx, raw in enumerate(lines):
        line_no = idx + 1
        s = raw
        # strip comments (a '#' outside quotes)
        out = []
        q = None
        for ch in s:
            if q:
                out.append(ch)
                if ch == q:
                    q = None
                continue
            if ch in ("'", '"'):
                q = ch
                out.append(ch)
                continue
            if ch == "#":
                break
            out.append(ch)
        s = "".join(out).strip()
        if not s:
            continue
        if s.startswith("|"):
            if not stmts:
                errors.append({"line": line_no, "message": "continuation line '|' without a preceding rule"})
                continue
            stmts[-1][3].append((line_no, s))
            continue
        if s.startswith("%"):
            parts = s.split()
            if parts[0] == "%start" and len(parts) == 2 and _NT_NAME_RE.match(parts[1]):
                stmts.append(["start", line_no, parts[1], []])
            else:
                errors.append({"line": line_no, "message": f"unknown directive {s!r} (only '%start NAME' is supported)"})
            continue
        if s.startswith("@"):
            m = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$", s)
            if not m:
                errors.append({"line": line_no, "message": "lemma class must look like '@NAME = lemma | lemma'"})
                continue
            stmts.append(["class", line_no, m.group(1), [(line_no, m.group(2))]])
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*->(.*)$", s)
        if not m:
            errors.append({"line": line_no, "message": "expected 'LHS -> symbols', '@CLASS = ...', '%start NAME' or a '|' continuation"})
            continue
        stmts.append(["rule", line_no, m.group(1), [(line_no, m.group(2))]])

    # 2) lemma classes
    for kind, line_no, head, body in stmts:
        if kind != "class":
            continue
        if head in g.classes:
            errors.append({"line": line_no, "message": f"lemma class @{head} defined twice"})
            continue
        words = []
        for ln, part in body:
            p = part.strip()
            if p.startswith("|"):
                p = p[1:]
            for w in p.split("|"):
                w = w.strip().strip("'\"").lower()
                if w:
                    words.append(w)
                elif p.strip():
                    errors.append({"line": ln, "message": f"empty member in lemma class @{head}"})
        if not words:
            errors.append({"line": line_no, "message": f"lemma class @{head} is empty"})
        g.classes[head] = set(words)

    # 3) productions
    defined = {}
    rule_stmts = [st for st in stmts if st[0] == "rule"]
    for st in stmts:
        if st[0] == "start":
            if g.start is not None:
                errors.append({"line": st[1], "message": "%start given twice"})
            g.start = st[2]
    if g.start is None and rule_stmts:
        g.start = rule_stmts[0][2]
    refs = []  # (sym, line)
    for _, line_no, lhs, body in rule_stmts:
        defined.setdefault(lhs, line_no)
        for ln, part in body:
            p = part.strip()
            if p.startswith("|"):
                p = p[1:]
            toks = _lex_rhs(p, ln, errors)
            if toks is None:
                continue
            if not toks:
                errors.append({"line": ln, "message": f"empty right-hand side for {lhs}"})
                continue
            rp = _RhsParser(toks, ln, errors)
            seqs = rp.parse_alt(True)
            if rp.i < len(toks):
                errors.append({"line": ln, "message": f"unexpected {toks[rp.i][1]!r}"})
            for s in seqs:
                if not s["items"]:
                    errors.append({"line": ln, "message": f"empty alternative for {lhs}"})
                    continue
                # collect references for validation
                stack = list(s["items"])
                while stack:
                    nd = stack.pop()
                    if nd[0] == "sym":
                        refs.append((nd[1], ln))
                    elif nd[0] == "group":
                        for ss in nd[1]:
                            stack.extend(ss["items"])
                    else:
                        stack.append(nd[1])
                text_r = lhs + " -> " + " ".join(_ast_text(x) for x in s["items"])
                if s["cat"]:
                    text_r += " {" + s["cat"] + "}"
                rhs = g._lower_items(lhs, s["items"], ln)
                g._add_rule(lhs, rhs, s["cat"], text_r, ln, False)

    if not rule_stmts:
        errors.append({"line": 1, "message": "grammar has no productions"})
    elif g.start not in defined:
        errors.append({"line": 1, "message": f"start symbol {g.start} has no productions"})
    reported = set()
    for sym, ln in refs:
        if sym[0] == "N" and sym[1] not in defined and (sym[1], ln) not in reported:
            reported.add((sym[1], ln))
            errors.append({"line": ln, "message": f"undefined nonterminal {sym[1]}"})
        if sym[0] == "C" and sym[1] not in g.classes and (sym[1], ln) not in reported:
            reported.add((sym[1], ln))
            errors.append({"line": ln, "message": f"undefined lemma class @{sym[1]}"})

    if errors:
        errors.sort(key=lambda e: e["line"])
        return None, errors

    # 4) nullable set
    changed = True
    while changed:
        changed = False
        for r in g.rules:
            if r.lhs in g.nullable:
                continue
            if all(s[0] == "N" and s[1] in g.nullable for s in r.rhs):
                g.nullable.add(r.lhs)
                changed = True

    # 5) cycle check: A =>+ A through unit-like productions (other symbols nullable)
    edges = {}
    for r in g.rules:
        for k, s in enumerate(r.rhs):
            if s[0] != "N":
                continue
            others = r.rhs[:k] + r.rhs[k + 1:]
            if all(o[0] == "N" and o[1] in g.nullable for o in others):
                edges.setdefault(r.lhs, []).append((s[1], r.line))
    state = {}
    cyc_errors = []

    def visit(a):
        state[a] = 1
        for b, ln in edges.get(a, []):
            st = state.get(b, 0)
            if st == 1:
                cyc_errors.append({"line": ln, "message": f"cyclic derivation {a.split('~')[0]} =>+ {b.split('~')[0]} (unit/nullable cycle)"})
            elif st == 0:
                visit(b)
        state[a] = 2

    for a in sorted(edges):
        if state.get(a, 0) == 0:
            visit(a)
    if cyc_errors:
        return None, cyc_errors

    g.visible_rules = sum(1 for r in g.rules if not r.hidden)
    g.visible_nonterminals = len(defined)
    return g, []


def _lower(s):
    return s.lower() if s else ""


def match_terminal(grammar, sym, tok):
    k = sym[0]
    if k == "L":
        return _lower(tok.get("lemma")) == sym[1] or _lower(tok.get("text")) == sym[1]
    if k == "C":
        cl = grammar.classes[sym[1]]
        return _lower(tok.get("lemma")) in cl or _lower(tok.get("text")) in cl
    if k == "P":
        xp = tok.get("xpos") or ""
        up = tok.get("upos") or ""
        if sym[2]:
            return xp.startswith(sym[1]) or up.startswith(sym[1])
        return xp == sym[1] or up == sym[1]
    if k == "A":
        return True
    if k == "W":
        return not _FINAL_PUNCT_RE.match(tok.get("text") or "")
    return False


class EarleyParser:
    def __init__(self, grammar):
        self.g = grammar

    def recognize(self, tokens):
        """Run the Earley recogniser.  Returns the set of completed (rule, start, end)."""
        g = self.g
        rules = g.rules
        n = len(tokens)
        charts = [[] for _ in range(n + 1)]
        seen = [set() for _ in range(n + 1)]
        waiting = [{} for _ in range(n + 1)]  # nt -> list of items waiting on it
        completed = set()
        # terminal match cache
        tcache = {}

        def add(k, item):
            if item in seen[k]:
                return
            seen[k].add(item)
            charts[k].append(item)
            r, d, _ = item
            rhs = rules[r].rhs
            if d < len(rhs) and rhs[d][0] == "N":
                waiting[k].setdefault(rhs[d][1], []).append(item)

        for r in g.by_lhs.get(g.start, []):
            add(0, (r, 0, 0))
        for k in range(n + 1):
            chart = charts[k]
            idx = 0
            while idx < len(chart):
                r, d, o = chart[idx]
                idx += 1
                rhs = rules[r].rhs
                if d < len(rhs):
                    sym = rhs[d]
                    if sym[0] == "N":
                        for r2 in g.by_lhs.get(sym[1], []):
                            add(k, (r2, 0, k))
                        if sym[1] in g.nullable:
                            add(k, (r, d + 1, o))
                    elif k < n:
                        key = (sym, k)
                        ok = tcache.get(key)
                        if ok is None:
                            ok = match_terminal(g, sym, tokens[k])
                            tcache[key] = ok
                        if ok:
                            add(k + 1, (r, d + 1, o))
                else:
                    completed.add((r, o, k))
                    lhs = rules[r].lhs
                    for (r2, d2, o2) in list(waiting[o].get(lhs, [])):
                        add(k, (r2, d2 + 1, o2))
        return completed

    def parse(self, tokens):
        g = self.g
        n = len(tokens)
        empty = {"matched": False, "category": None, "rule": None, "tree": None, "frames": []}
        if n == 0 or g is None:
            return empty
        completed = self.recognize(tokens)
        rules = g.rules
        # candidates: (lhs, start) -> sorted [(rule, end)] by rule asc, end desc
        cands = {}
        for (r, o, k) in completed:
            cands.setdefault((rules[r].lhs, o), []).append((r, k))
        for key in cands:
            cands[key].sort(key=lambda x: (x[0], -x[1]))
        compset = completed
        memo_seq = {}
        memo_rule = {}
        in_progress = set()

        def build_rule(r, i, j):
            key = (r, i, j)
            if key in memo_rule:
                return memo_rule[key]
            if key in in_progress:
                return None
            in_progress.add(key)
            kids = seq(r, 0, i, j)
            in_progress.discard(key)
            node = None
            if kids is not None:
                node = {"rule": r, "children": kids}
            memo_rule[key] = node
            return node

        def seq(r, m, at, j):
            key = (r, m, at, j)
            if key in memo_seq:
                return memo_seq[key]
            rhs = rules[r].rhs
            res = None
            if m == len(rhs):
                res = [] if at == j else None
            else:
                sym = rhs[m]
                if sym[0] != "N":
                    if at < j and match_terminal(g, sym, tokens[at]):
                        rest = seq(r, m + 1, at + 1, j)
                        if rest is not None:
                            res = [{"sym": sym, "token": at}] + rest
                else:
                    for (r2, e) in cands.get((sym[1], at), []):
                        if e > j:
                            continue
                        rest = seq(r, m + 1, e, j)
                        if rest is None:
                            continue
                        child = build_rule(r2, at, e)
                        if child is None:
                            continue
                        res = [child] + rest
                        break
            memo_seq[key] = res
            return res

        top = None
        for r in g.by_lhs.get(g.start, []):
            if (r, 0, n) in compset:
                top = build_rule(r, 0, n)
                if top is not None:
                    break
        if top is None:
            return empty

        frames = []  # outermost annotated rules

        def convert(node, inside):
            if "token" in node:
                return [{"label": sym_text(node["sym"]), "token": node["token"]}]
            rule = rules[node["rule"]]
            ann = rule.category is not None
            if ann and not inside:
                frames.append(rule)
            kids = []
            for ch in node["children"]:
                kids.extend(convert(ch, inside or ann))
            if rule.hidden:
                return kids
            return [{"label": rule.lhs, "children": kids}]

        tree = convert(top, False)[0]
        if not frames:
            return {"matched": True, "category": None, "rule": None, "tree": tree, "frames": []}
        best = frames[0]
        for fr in frames[1:]:
            if BLOOM_RANK[fr.category] > BLOOM_RANK[best.category]:
                best = fr
        return {
            "matched": True,
            "category": best.category,
            "rule": best.text,
            "tree": tree,
            "frames": [{"category": fr.category, "rule": fr.text} for fr in frames],
        }


class CFG:
    """Convenience wrapper: compile + parse, recompilable at runtime."""

    def __init__(self, text):
        self.text = ""
        self.grammar = None
        self.parser = None
        self.set(text)

    def set(self, text):
        g, errors = compile_grammar(text)
        if errors:
            return {"ok": False, "errors": errors, "rules": 0, "nonterminals": 0}
        self.text = text
        self.grammar = g
        self.parser = EarleyParser(g)
        return {"ok": True, "errors": [], "rules": g.visible_rules, "nonterminals": g.visible_nonterminals}

    def parse(self, tokens):
        return self.parser.parse(tokens)
