"""End-to-end behaviour of the question-analysis pipeline."""
import pytest

from qrux_nlp.classifier import LABELS


@pytest.mark.parametrize("q,label", [
    ("Define entropy.", "definition"),
    ("What is meant by a firewall?", "definition"),
    ("Explain how a transistor works as a switch.", "explanation"),
    ("Why does ice float on water?", "explanation"),
    ("Differentiate between TCP and UDP.", "comparison"),
    ("Explain the difference between RAM and ROM.", "comparison"),
    ("Calculate the GPA of a student with grades 8, 9 and 7.", "application"),
    ("How can Dijkstra's algorithm be used to find the shortest route between two cities?", "application"),
])
def test_known_questions(engine, q, label):
    assert engine.analyze(q)["prediction"]["label"] == label


def test_analysis_shape(engine):
    a = engine.analyze("Compare mitosis and meiosis.")
    p = a["prediction"]
    assert set(p["probs"]) == set(LABELS)
    assert abs(sum(p["probs"].values()) - 1) < 1e-9
    assert p["explanation"] and a["bloom"]["level"] == 4
    assert a["cfg"]["matched"] and a["cfg"]["category"] == "comparison"
    assert set(a["timings"]) >= {"tokenize", "tag", "parse", "cfg", "features", "classify", "total"}


def test_compound_question_takes_highest_bloom_level(engine):
    a = engine.analyze("Define a hash table. Compare it with a binary search tree.")
    assert len(a["clauses"]) == 2
    assert a["prediction"]["label"] == "comparison"


def test_segment_and_audit(engine):
    paper = "PART A\nAnswer any five.\n1. Define entropy.\n2. Compare TCP and UDP.\n3 (a) Why does ice float?\n(b) Calculate 2+2."
    segs = engine.segment_paper(paper)
    assert [s["number"] for s in segs][:2] == ["1", "2"]
    r = engine.audit_paper(paper)
    assert len(r["items"]) == len(segs)
    assert 0 <= r["balance"]["score0to100"] <= 100


def test_transform_is_verified_by_the_classifier(engine):
    r = engine.transform("What is overfitting?", "application")
    assert r["candidates"] and r["candidates"][0]["verified"]
    for c in r["candidates"]:
        assert c["verified"] == (c["predicted"] == "application")


def test_blueprint_sections(engine):
    r = engine.blueprint("Compare TCP and UDP.")
    assert r["label"] == "comparison"
    assert any(s.get("table") for s in r["sections"])


def test_online_learning_and_reset(engine):
    q = "Entropy?"
    before = engine.analyze(q)["prediction"]["label"]
    target = "application" if before != "application" else "explanation"
    r = engine.learn(q, target)
    assert r["predicted_after"] == target
    engine.reset_learning()
    assert engine.analyze(q)["prediction"]["label"] == before


def test_grammar_recompiles_and_reports_errors(engine):
    res = engine.grammar.set("S -> UNDEFINED {definition}")
    assert not res["ok"] and res["errors"][0]["line"] == 1
    assert engine.grammar.reset()["ok"]
