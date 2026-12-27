"""BF experiment design: block-19 cross-notation number matching.

Question: at block 19, does role-aware cross-notation number matching
generalize when NO target tens or units were seen during fitting?
"""

VALUES = [10 * t + u for t in range(3, 9) for u in range(1, 9)]
OPPONENTS = {
    (False, "low"): 21,
    (False, "high"): 97,
    (True, "low"): 24,
    (True, "high"): 99,
}


def folds():
    """Yield four (train, test) lists of 12 VALUES with disjoint digits.

    Partitions tens and units by parity so each of the 48 targets is tested
    once and no fold shares any tens or units digit between train and test.
    """
    assert len(VALUES) == 48 and len(set(VALUES)) == 48
    seen_test = set()
    for t_par in (1, 0):
        for u_par in (1, 0):
            test = [v for v in VALUES if (v // 10) % 2 == t_par and (v % 10) % 2 == u_par]
            train = [v for v in VALUES if (v // 10) % 2 != t_par and (v % 10) % 2 != u_par]
            assert len(test) == 12 and len(train) == 12
            assert {v // 10 for v in train}.isdisjoint({v // 10 for v in test})
            assert {v % 10 for v in train}.isdisjoint({v % 10 for v in test})
            seen_test.update(test)
            yield train, test
    assert seen_test == set(VALUES)


def matched(train, test):
    """Return 12 VALUES controls sharing exactly one digit part with train.

    Selects 6 values with familiar tens only and 6 with familiar units only,
    balanced across both kinds, with no overlap with train or test.
    """
    tr_set, te_set = set(train), set(test)
    assert tr_set <= set(VALUES) and te_set <= set(VALUES) and tr_set.isdisjoint(te_set)
    tr_t, tr_u = {v // 10 for v in train}, {v % 10 for v in train}
    same_t = [v for v in VALUES if v // 10 in tr_t and v % 10 not in tr_u]
    same_u = [v for v in VALUES if v // 10 not in tr_t and v % 10 in tr_u]

    def pick(xs):
        return [v for i, v in enumerate(xs) if (i // 4 + i % 4) % 2 == 0]

    out = pick(same_t) + pick(same_u)
    assert len(out) == 12 and len(set(out)) == 12
    assert set(out).isdisjoint(tr_set) and set(out).isdisjoint(te_set)
    assert sum(v // 10 in tr_t and v % 10 not in tr_u for v in out) == 6
    assert sum(v // 10 not in tr_t and v % 10 in tr_u for v in out) == 6
    return out


def pairs(values, slot, rule, side, reference=False):
    """Build (rule, a, b) triples placing each value in slot 0 or 1.

    Opponents are low=21/high=97 (query) or low=24/high=99 (reference).
    Rule 0 selects the smaller number; rule 1 selects the larger number.
    """
    assert slot in (0, 1) and rule in (0, 1) and side in ("low", "high")
    assert isinstance(reference, bool)
    vals = list(values)
    opp = OPPONENTS[(reference, side)]
    assert all((opp < v if side == "low" else v < opp) for v in vals)
    return [(rule, v, opp) if slot == 0 else (rule, opp, v) for v in vals]
