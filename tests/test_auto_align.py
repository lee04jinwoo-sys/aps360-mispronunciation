"""Experiment C: windows cut at forced-alignment instead of hand-marked boundaries."""
from src import auto_align
from src.textgrid import PhoneSegment


def ann(canonical, error, s, e, perceived=None):
    return PhoneSegment(s, e, canonical, perceived or canonical, error)


def test_pairs_each_labelled_phone_with_its_aligned_span():
    annotation = [ann("DH", "s", 0.10, 0.15, "D"), ann("AH", "correct", 0.15, 0.25), ann("T", "d", 0.25, 0.27)]
    aligned = [ann("DH", "correct", 0.08, 0.14), ann("AH", "correct", 0.14, 0.22), ann("T", "correct", 0.22, 0.30)]
    pairs = auto_align.paired_spans(annotation, aligned)
    assert [(p.phone, p.label) for p in pairs] == [("DH", 1), ("AH", 0), ("T", 1)]
    assert pairs[0].oracle == (0.10, 0.15) and pairs[0].auto == (0.08, 0.14)


def test_additions_are_skipped_before_matching():
    annotation = [ann("AH", "correct", 0.0, 0.1), ann("", "a", 0.1, 0.12, "R"), ann("T", "correct", 0.12, 0.2)]
    aligned = [ann("AH", "correct", 0.0, 0.11), ann("T", "correct", 0.11, 0.2)]
    assert [p.phone for p in auto_align.paired_spans(annotation, aligned)] == ["AH", "T"]


def test_mismatched_sequences_return_none():
    annotation = [ann("AX", "correct", 0.0, 0.1)]
    aligned = [ann("AH", "correct", 0.0, 0.1)]
    assert auto_align.paired_spans(annotation, aligned) is None
