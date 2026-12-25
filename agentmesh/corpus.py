"""Small built-in lookup corpus.

Deliberately tiny and static: the point of this repo is the
planner/worker/checker loop, not retrieval. Keys are matched
case-insensitively; fields are exact.
"""
from __future__ import annotations

CORPUS: dict[str, dict[str, str | int]] = {
    "France": {"capital": "Paris", "currency": "Euro"},
    "Japan": {"capital": "Tokyo", "currency": "Yen"},
    "Brazil": {"capital": "Brasilia", "currency": "Real"},
    "Canada": {"capital": "Ottawa", "currency": "Canadian dollar"},
    "Australia": {"capital": "Canberra", "currency": "Australian dollar"},
    "Egypt": {"capital": "Cairo", "currency": "Egyptian pound"},
    "India": {"capital": "New Delhi", "currency": "Rupee"},
    "Germany": {"capital": "Berlin", "currency": "Euro"},
    "Spain": {"capital": "Madrid", "currency": "Euro"},
    "Italy": {"capital": "Rome", "currency": "Euro"},
    "Norway": {"capital": "Oslo", "currency": "Norwegian krone"},
    "Kenya": {"capital": "Nairobi", "currency": "Kenyan shilling"},
    "iron": {"symbol": "Fe", "atomic_number": 26},
    "oxygen": {"symbol": "O", "atomic_number": 8},
    "gold": {"symbol": "Au", "atomic_number": 79},
    "carbon": {"symbol": "C", "atomic_number": 6},
    "sodium": {"symbol": "Na", "atomic_number": 11},
    "helium": {"symbol": "He", "atomic_number": 2},
    "copper": {"symbol": "Cu", "atomic_number": 29},
    "zinc": {"symbol": "Zn", "atomic_number": 30},
}

FIELDS = frozenset(f for entry in CORPUS.values() for f in entry)


def canonical_key(key: str) -> str | None:
    """Return the corpus key matching ``key`` case-insensitively, or None."""
    lowered = key.strip().lower()
    for candidate in CORPUS:
        if candidate.lower() == lowered:
            return candidate
    return None
