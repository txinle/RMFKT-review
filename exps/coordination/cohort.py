"""Check supplied frozen identities and public query plans without splitting or I/O."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite


_MAIN = {"fit": 840, "validation": 120, "test": 240}
_TENTHS = {"fit": 7, "validation": 1, "test": 2}
Roster = Mapping[str, Iterable[str]]
Identifier = str | int


@dataclass(frozen=True)
class FrozenQuery:
    """One prespecified query in the shared KT3/KT4 identifier space.

    Use the frozen clock unit and ordered public packet/response IDs. Payloads,
    answer labels, and source-specific packet contents have no place here.
    """

    student: str
    query_id: Identifier
    menu: tuple[Identifier, ...]
    target_ids: tuple[Identifier, ...]
    cutoff: int | float
    observed: int | None = None


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _identifier(value: object) -> bool:
    return _name(value) or type(value) is int


def _roster(roster: Roster, scope: str) -> tuple[dict[str, str], dict]:
    if scope not in ("main", "full", "eda", "eedi"):
        raise ValueError("scope must be main, full, eda or eedi")
    if set(roster) != set(_MAIN):
        raise ValueError("expected exactly fit, validation, and test roles")
    membership = {}
    counts = {}
    for role in _MAIN:
        ids = roster[role]
        if isinstance(ids, (str, bytes)):
            raise ValueError("each role requires a collection of anonymous IDs")
        start = len(membership)
        for student in ids:
            if not _name(student) or student in membership:
                raise ValueError("empty, malformed, repeated, or overlapping anonymous ID")
            membership[student] = role
        counts[role] = len(membership) - start
    total = len(membership)
    if scope in ("main", "eedi"):
        if counts != _MAIN:
            raise ValueError("main and Eedi require 1200 students split 840/120/240")
    elif not total or any(abs(10 * counts[r] - total * _TENTHS[r]) > 10 for r in _MAIN):
        raise ValueError("supplementary roster must be nonempty and within one student per role of 7:1:2")
    return membership, {"scope": scope, "total": total, "counts": counts}


def validate_cohort(roster: Roster, *, scope: str = "main") -> dict:
    """Report actual counts. Only an explicit full/eda scope relaxes main quotas."""
    return _roster(roster, scope)[1]


def _query_index(queries: Iterable[FrozenQuery], membership: dict[str, str],
                 roles: Sequence[str]) -> tuple[dict, dict[str, int]]:
    index = {}
    counts = dict.fromkeys(roles, 0)
    covered = set()
    for row in queries:
        if not isinstance(row, FrozenQuery) or not _name(row.student):
            raise ValueError("expected a frozen query with an anonymous student ID")
        role = membership.get(row.student)
        if role not in counts:
            raise ValueError("query outside the declared roster or query roles")
        if (not _identifier(row.query_id) or type(row.cutoff) not in (int, float)
                or not isfinite(row.cutoff)):
            raise ValueError("expected a query ID and finite frozen cutoff")
        for items in (row.menu, row.target_ids):
            if not isinstance(items, tuple) or not all(map(_identifier, items)):
                raise ValueError("menu and target IDs must be ordered tuples of public IDs")
        if not row.target_ids:
            raise ValueError("a prespecified query must name its target responses")
        key = (row.student, row.query_id)
        if key in index:
            raise ValueError("repeated query for one student")
        index[key] = row
        covered.add(row.student)
        counts[role] += 1
    if not index or len(covered) != sum(role in counts for role in membership.values()):
        raise ValueError("incomplete query coverage for the declared roles")
    return index, counts


def validate_ednet_pair(
    kt3_roster: Roster,
    kt4_roster: Roster,
    kt3_queries: Iterable[FrozenQuery],
    kt4_queries: Iterable[FrozenQuery],
    *,
    scope: str = "main",
    query_roles: Sequence[str] = ("fit", "validation"),
) -> dict:
    """Match all roles, then each declared role's complete public query plan.

    Row order is immaterial. The two frozen manifests must already use shared
    IDs. No intersection, resampling, or inferred crosswalk is performed.
    """
    if scope not in ("main", "full"):
        raise ValueError("EdNet pairing supports main and full scopes")
    if (not query_roles or len(set(query_roles)) != len(query_roles)
            or not set(query_roles).issubset(_MAIN)):
        raise ValueError("expected distinct declared query roles")
    first, report = _roster(kt3_roster, scope)
    second, _ = _roster(kt4_roster, scope)
    if first != second:
        raise ValueError("KT3 and KT4 must share all anonymous IDs and roles")
    left, counts = _query_index(kt3_queries, first, query_roles)
    right, _ = _query_index(kt4_queries, second, query_roles)
    if left != right:
        raise ValueError("KT3 and KT4 differ in query IDs, cutoffs, ordered menus, or targets")
    return {**report, "query_counts": counts}
