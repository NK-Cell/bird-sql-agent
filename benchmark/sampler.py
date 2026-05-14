"""Stratified sampling from mini_dev_sqlite.json by difficulty.

Allocation: simple 30%, moderate 50%, challenging 20%.
Uses separate random.Random instance (never touches global random state).
"""

import json
import random
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "mini_dev_sqlite.json"


def _load_data() -> list[dict]:
    with open(DATA_PATH) as f:
        return json.load(f)


def _group_by_difficulty(records: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {"simple": [], "moderate": [], "challenging": []}
    for r in records:
        groups[r["difficulty"]].append(r)
    return groups


def _allocate(count: int, available: dict[str, int]):
    """Stratified allocation: simple 30%, moderate 50%, challenging 20%.

    Uses round-to-nearest for simple/moderate, then derives challenging
    so the three always sum to *count*. If a category lacks enough records,
    the shortfall is redistributed to others (moderate first, then simple,
    then challenging).
    """
    simple_target = round(count * 0.30)
    moderate_target = round(count * 0.50)
    challenging_target = count - simple_target - moderate_target

    simple = min(simple_target, available["simple"])
    moderate = min(moderate_target, available["moderate"])
    challenging = min(challenging_target, available["challenging"])

    shortfall = count - (simple + moderate + challenging)

    # Redistribute to categories with remaining capacity
    for diff in ("moderate", "simple", "challenging"):
        while shortfall > 0:
            cap = available[diff]
            current = {"simple": simple, "moderate": moderate, "challenging": challenging}[diff]
            if current >= cap:
                break
            if diff == "simple":
                simple += 1
            elif diff == "moderate":
                moderate += 1
            else:
                challenging += 1
            shortfall -= 1

    return simple, moderate, challenging


def sample_questions(count: int, seed: int = 42) -> list[dict]:
    """Stratified sampling of questions from mini_dev_sqlite.json.

    Parameters
    ----------
    count : int
        Number of questions to return. Clamped to [0, 500].
    seed : int, optional
        Seed for deterministic sampling (default 42).

    Returns
    -------
    list[dict]
        Each dict has keys: question_id, db_id, question, evidence, SQL, difficulty.
    """
    if count < 1:
        return []
    count = min(count, 500)

    records = _load_data()
    groups = _group_by_difficulty(records)
    available = {d: len(groups[d]) for d in ("simple", "moderate", "challenging")}

    simple_n, moderate_n, challenging_n = _allocate(count, available)

    rng = random.Random(seed)
    samples: list[dict] = []
    if simple_n > 0:
        samples.extend(rng.sample(groups["simple"], simple_n))
    if moderate_n > 0:
        samples.extend(rng.sample(groups["moderate"], moderate_n))
    if challenging_n > 0:
        samples.extend(rng.sample(groups["challenging"], challenging_n))

    return samples


def count_by_difficulty(samples: list[dict]) -> dict[str, int]:
    """Return counts per difficulty level for a list of sampled questions.

    Parameters
    ----------
    samples : list[dict]
        Question dicts as returned by *sample_questions*.

    Returns
    -------
    dict[str, int]
        Keys: simple, moderate, challenging.
    """
    counts: dict[str, int] = {"simple": 0, "moderate": 0, "challenging": 0}
    for s in samples:
        counts[s["difficulty"]] += 1
    return counts
