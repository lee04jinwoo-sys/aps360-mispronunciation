from pathlib import Path

import pytest

from src import self_record as sr

WORDS = [("for", ["F", "AO1", "R"]), ("the", ["DH", "AH0"]), ("twentieth", ["T", "W", "EH1", "N", "T", "IY0", "IH0", "TH"]),
         ("time", ["T", "AY1", "M"]), ("that", ["DH", "AE1", "T"]), ("very", ["V", "EH1", "R", "IY0"])]


def test_choose_errors_one_per_word_max_three_and_types_spread_first():
    errs = sr.choose_errors(WORDS, max_errors=3)
    assert len(errs) == 3
    assert len({e["word"] for e in errs}) == 3
    # distinct substitution types are preferred before repeating one
    assert len({e["canonical"] for e in errs}) == 3
    for e in errs:
        assert WORDS[e["word"]][1][e["phone"]].rstrip("012") == e["canonical"]
        assert e["substitute"] == sr.SUBS[e["canonical"]]


def test_choose_errors_is_deterministic():
    assert sr.choose_errors(WORDS) == sr.choose_errors(WORDS)


def test_labels_correct_reading_all_zero_error_reading_marks_chosen():
    errs = sr.choose_errors(WORDS, max_errors=3)
    n = sum(len(p) for _, p in WORDS)
    assert sr.labels(WORDS, errs, "correct") == [0] * n
    lab = sr.labels(WORDS, errs, "error")
    assert len(lab) == n and sum(lab) == 3
    flat = [(wi, pi) for wi, (_, ps) in enumerate(WORDS) for pi in range(len(ps))]
    for e in errs:
        assert lab[flat.index((e["word"], e["phone"]))] == 1


def test_canonical_phones_strip_stress():
    assert sr.canonical_phones(WORDS)[:5] == ["F", "AO", "R", "DH", "AH"]


TG = Path("data/l2arctic/YKWK/annotation/arctic_a0003.TextGrid")


@pytest.mark.skipif(not TG.exists(), reason="L2-ARCTIC not available")
def test_read_words_phones_real_file_groups_canonical_phones_by_word():
    words = sr.read_words_phones(TG)
    assert [w for w, _ in words][:3] == ["for", "the", "twentieth"]
    assert words[1][1] == ["DH", "AH0"]
    assert words[2][1][-1] == "TH"


def test_r_is_planned_only_before_a_vowel():
    assert sr.choose_errors([("here", ["HH", "IY1", "R"]), ("stared", ["S", "T", "EH1", "R", "D"])]) == []
    errs = sr.choose_errors([("grew", ["G", "R", "UW1"])])
    assert errs == [{"word": 0, "phone": 1, "canonical": "R", "substitute": "L"}]


def test_utt_id_and_alignment_input_force_canonical_pronunciation():
    assert sr.utt_id("arctic_a0020", "correct") == "sra0020c"
    assert sr.utt_id("arctic_a0020", "error") == "sra0020e"
    text, lex = sr.alignment_input("sra0020e", WORDS[:2])
    assert text == "sra0020ew0 sra0020ew1"
    assert lex == {"sra0020ew0": ["F", "AO1", "R"], "sra0020ew1": ["DH", "AH0"]}


def test_flag_counts_by_phone_counts_majority_flags_per_phone():
    import numpy as np
    from src.run_self_record import flag_counts
    phone = np.array(["DH", "DH", "Z", "M", "Z"])
    frac = np.array([1.0, 0.6, 0.4, 0.0, 0.8])  # fraction of seeds flagging
    assert flag_counts(phone, frac, ("DH", "Z")) == {"DH": {"n": 2, "flagged": 2}, "Z": {"n": 2, "flagged": 1}}
