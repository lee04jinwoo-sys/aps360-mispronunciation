import numpy as np

from src import recalibrate as rc


def _speakers(n_child=8, n_adult=6):
    spk = np.array([f"c{i}" for i in range(n_child)] + [f"a{i}" for i in range(n_adult)])
    child = {s: s.startswith("c") for s in spk}
    return spk, child


def test_split_is_speaker_disjoint_and_stratified():
    spk, child = _speakers()
    pool, ev = rc.split_speakers(spk, child, seed=3)
    assert set(pool).isdisjoint(ev)
    assert set(pool) | set(ev) == set(spk)
    assert sum(child[s] for s in pool) == 4 and sum(not child[s] for s in pool) == 3


def test_split_rounds_down_into_pool():
    spk, child = _speakers(n_child=5, n_adult=3)
    pool, _ = rc.split_speakers(spk, child, seed=0)
    assert sum(child[s] for s in pool) == 2 and sum(not child[s] for s in pool) == 1


def test_split_is_deterministic_and_differs_by_seed():
    spk, child = _speakers()
    assert rc.split_speakers(spk, child, 1) == rc.split_speakers(spk, child, 1)
    assert rc.split_speakers(spk, child, 1)[0] != rc.split_speakers(spk, child, 2)[0]


def test_evaluate_split_recalibration_beats_wrong_threshold():
    # Scores separate classes around 0.8, but the original threshold is 0.3 (too low).
    rng = np.random.default_rng(0)
    spk = np.repeat([f"c{i}" for i in range(4)] + [f"a{i}" for i in range(4)], 200)
    child = {s: s.startswith("c") for s in np.unique(spk)}
    y = (rng.random(len(spk)) < 0.05).astype(int)
    s = np.where(y == 1, rng.uniform(0.75, 1.0, len(y)), rng.uniform(0.0, 0.85, len(y)))
    r = rc.evaluate_split(y, s, spk, child, original_t=0.3, seed=0, cal_sizes=(2, None))
    assert r["recalibrated"]["all"]["f1"] > r["original"]["f1"] + 0.2
    assert r["oracle"]["f1"] >= r["recalibrated"]["all"]["f1"] - 1e-12
    assert set(r["recalibrated"]) == {"2", "all"}
    assert r["n_eval_speakers"] == 4


def test_gap_closed():
    assert abs(rc.gap_closed(0.1, 0.3, 0.5) - 0.5) < 1e-12
    assert rc.gap_closed(0.1, 0.1, 0.1) == 0.0
