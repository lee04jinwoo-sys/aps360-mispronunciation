"""speechocean762 preparation (results/new_data_protocol.md, Experiment D)."""
import pytest

from src import speechocean as so

UTT = {
    "words": [
        {"text": "MARK", "phones": ["M", "AA0", "R", "K"], "phones-accuracy": [2.0, 0.4, 1.8, 0.0]},
        {"text": "IS", "phones": ["IH0", "Z"], "phones-accuracy": [0.6, 1.0]},
    ]
}


def test_canonical_phones_strip_stress_and_keep_order():
    assert so.canonical_phones(UTT) == ["M", "AA", "R", "K", "IH", "Z"]


def test_label_is_accuracy_below_cut():
    assert so.phone_labels(UTT) == [0, 1, 0, 1, 0, 0]
    assert so.phone_labels(UTT, cut=1.0) == [0, 1, 0, 1, 1, 0]


def test_out_of_inventory_phone_is_reported():
    bad = {"words": [{"text": "X", "phones": ["Q1"], "phones-accuracy": [2.0]}]}
    assert not so.in_inventory(bad)
    assert so.in_inventory(UTT)


def test_alignment_input_uses_unique_tokens_with_given_pronunciation():
    text, lexicon = so.alignment_input("u0042", UTT)
    tokens = text.split()
    assert len(tokens) == 2 and len(set(tokens)) == 2
    assert lexicon[tokens[0]] == ["M", "AA0", "R", "K"]  # stress kept for the ARPA acoustic model
    assert lexicon[tokens[1]] == ["IH0", "Z"]
    assert all(t.startswith("u0042") for t in tokens)


def test_match_alignment_returns_spans_when_sequences_agree():
    segs = [("M", 0.0, 0.1), ("AA", 0.1, 0.2), ("R", 0.2, 0.3), ("K", 0.3, 0.35), ("IH", 0.4, 0.5), ("Z", 0.5, 0.6)]
    assert so.match_alignment(["M", "AA", "R", "K", "IH", "Z"], segs) == [(s, e) for _, s, e in segs]


def test_match_alignment_rejects_a_different_sequence():
    segs = [("M", 0.0, 0.1), ("AA", 0.1, 0.2)]
    assert so.match_alignment(["M", "AH"], segs) is None
    assert so.match_alignment(["M"], segs) is None
