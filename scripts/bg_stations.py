"""Stimuli module for the BG departure/arrival generalization experiment."""

from collections.abc import Iterator
from itertools import product


def instruction(origin: int, query: int, reference: bool | int) -> str:
    """Return a short prompt instruction for (origin, query, reference).

    origin: 0 if station A is departure (A -> B), 1 if station B is (B -> A).
    query: 0 to ask for the departure station, 1 for the arrival station.
    reference: selects between two paraphrase templates (False/0 or True/1).
    """
    if origin not in (0, 1) or query not in (0, 1):
        raise ValueError("origin and query must be 0 or 1")
    src, dst = ("A", "B") if origin == 0 else ("B", "A")
    target = "departure" if query == 0 else "arrival"
    if reference:
        return (
            f"Consider a trip from station {src} to station {dst}. "
            f"Name the {target} station. Reply with A or B only."
        )
    return (
        f"A journey goes from station {src} to station {dst}. "
        f"Which station is the {target}? Reply with A or B only."
    )


def format_prompt(
    station_a: str | int, station_b: str | int, origin: int, query: int, reference: bool | int
) -> str:
    """Format two separately labeled stations A and B with the task instruction."""
    return f"Station A: {station_a}\nStation B: {station_b}\n{instruction(origin, query, reference)}"


def expected(origin: int, query: int) -> int:
    """Return expected answer index (0 for A, 1 for B)."""
    if origin not in (0, 1) or query not in (0, 1):
        raise ValueError("origin and query must be 0 or 1")
    return origin ^ query


def role(slot: int, origin: int) -> int:
    """Return role of the station at slot (0=A, 1=B): 0 for departure, 1 for arrival."""
    if slot not in (0, 1) or origin not in (0, 1):
        raise ValueError("slot and origin must be 0 or 1")
    return slot ^ origin


def contexts() -> Iterator[tuple[int, int, int, int]]:
    """Yield all 16 binary (slot, origin, query, reference) context tuples."""
    yield from product((0, 1), repeat=4)


def check_balance() -> None:
    """Verify factorial balance and independence across all 16 contexts."""
    ctxs = list(contexts())
    assert len(ctxs) == 16 and len(set(ctxs)) == 16
    for i in range(4):
        assert sum(c[i] for c in ctxs) == 8
    exps = [expected(o, q) for _, o, q, _ in ctxs]
    roles = [role(s, o) for s, o, _, _ in ctxs]
    assert sum(exps) == 8 and sum(roles) == 8
    for pair in product((0, 1), repeat=2):
        assert sum((r, e) == pair for r, e in zip(roles, exps)) == 4
        assert sum((c[0], e) == pair for c, e in zip(ctxs, exps)) == 4
    texts = {instruction(o, q, r) for _, o, q, r in ctxs}
    assert len(texts) == 8 and all("A or B only" in t for t in texts)


if __name__ == "__main__":
    check_balance()
