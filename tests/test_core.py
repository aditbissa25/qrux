"""Tokenizer, lemmatizer, tagger and parser behave as documented."""
from qrux_nlp.tokenizer import tokenize


def toks(s):
    return [t["text"] for t in tokenize(s)]


def test_tokenizer_clitics_and_punct():
    assert toks("Why don't we use TCP?") == ["Why", "do", "n't", "we", "use", "TCP", "?"]


def test_tokenizer_offsets_roundtrip():
    s = "Compute the GPA for 3.5, 4.0 and 2.8 (5 marks)."
    for t in tokenize(s):
        assert s[t["start"]:t["end"]] == t["text"]
    assert "3.5" in toks(s) and "(" in toks(s)


def test_tokenizer_keeps_abbreviations_urls_and_prefixes():
    assert "e.g." in toks("Name a protocol, e.g. HTTP, used by www.example.com today")
    assert "www.example.com" in toks("Visit www.example.com now")
    assert "non-linear" in toks("Is the function non-linear?")


def test_lemmatizer_irregulars(engine):
    lem = engine.core.lemmatizer
    assert lem.lemmatize("children", "NOUN") == "child"
    assert lem.lemmatize("went", "VERB") == "go"
    assert lem.lemmatize("differs", "VERB") == "differ"
    assert lem.lemmatize("studies", "NOUN") == "study"


def test_parse_is_a_single_rooted_tree(engine):
    out = engine.core.process("Differentiate between TCP and UDP with suitable examples.")
    tokens = out["tokens"]
    roots = [t for t in tokens if t["head"] == -1]
    assert len(roots) == 1
    assert roots[0]["text"] == "Differentiate"
    for t in tokens:
        assert t["head"] == -1 or 0 <= t["head"] < len(tokens)


def test_coordination_is_found(engine):
    tokens = engine.core.process("Compare mitosis and meiosis.")["tokens"]
    by = {t["text"]: t for t in tokens}
    assert by["meiosis"]["deprel"] == "conj"
