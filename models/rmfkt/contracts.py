"""Frozen, per-query inputs. No corpus access, time reconstruction or label imputation."""

from collections.abc import Set
from dataclasses import dataclass, field
from itertools import islice
from math import isclose, isfinite
from typing import Mapping

import torch
from torch import Tensor


@dataclass(frozen=True)
class Graph:
    """A permitted local subgraph, with rows indexed into the fitted vocabularies."""

    items: Tensor                   # [I] global item indices
    concepts: Tensor                # [K] global KC indices
    links: Tensor                   # [I, K] normalized direct KC weights, or all zero
    neighbors: Tensor               # [K, K] one-hop weights, no self edges
    item_text: Tensor | None = None  # optional [I, F] frozen features; zero row = absent
    kc_text: Tensor | None = None
    item_image: Tensor | None = None
    item_kc_text: Tensor | None = None
    # Frozen fit-base priors, with the query owner removed before all aggregations.
    item_stats: Tensor | None = None  # [I,8] rate, people, attempts, peer rate/people/items/overlap/attempts
    kc_stats: Tensor | None = None    # [K,3] rate, people, attempts
    population_stats: Tensor | None = None  # [3] rate, people, attempts
    population_edges: Tensor | None = None  # [3,E] fit student row, item row, observed outcome

    def __post_init__(self):
        for ids in (self.items, self.concepts):
            if (ids.ndim != 1 or ids.dtype != torch.long or (ids < 0).any()
                    or ids.unique().numel() != ids.numel()):
                raise ValueError("expected unique, non-negative graph indices")
        i, k = len(self.items), len(self.concepts)
        if not i or self.links.shape != (i, k) or self.neighbors.shape != (k, k):
            raise ValueError("incompatible graph axes")
        for matrix in (self.links, self.neighbors):
            degree = matrix.sum(-1)
            if (not matrix.is_floating_point() or not torch.isfinite(matrix).all()
                    or (matrix < 0).any() or not ((degree == 0) | ((degree - 1).abs() < 1e-5)).all()):
                raise ValueError("graph rows must be non-negative and normalized or empty")
        if self.neighbors.diagonal().any():
            raise ValueError("unexpected self edge")
        for table, size in ((self.item_text, i), (self.item_image, i), (self.item_kc_text, i), (self.kc_text, k)):
            if table is not None and (table.ndim != 2 or len(table) != size):
                raise ValueError("text table does not match graph")
        priors = (self.item_stats, self.kc_stats, self.population_stats)
        if any(t is not None for t in priors):
            for t, shape in zip(priors, ((i, 8), (k, 3), (3,)), strict=True):
                if (t is None or t.shape != shape or not t.is_floating_point()
                        or not torch.isfinite(t).all() or (t < 0).any() or (t[..., 0] > 1).any()):
                    raise ValueError("invalid frozen population statistics")
            if (self.item_stats[:, 3] > 1).any():
                raise ValueError("invalid other-item rate")
        edges = self.population_edges
        if edges is not None:
            if (edges.ndim != 2 or edges.shape[0] != 3 or edges.dtype != torch.long
                    or (edges < 0).any() or (edges[1] >= i).any() or (edges[2] > 1).any()):
                raise ValueError("invalid population edge")
            if self.population_stats is not None and self.population_stats[2] != edges.shape[1]:
                raise ValueError("population edge count differs from frozen statistics")


@dataclass(frozen=True)
class Event:
    """Public directory entry. One canonical key per independent root observation."""

    key: str
    source: str
    released: float                # same clock as Group.at and Query.cutoff, in days
    item: int | None = None        # local item index, never a generated KC
    requires: tuple[str, ...] = () # already revealed context needed to interpret a unit
    excludes: tuple[str, ...] = () # incompatible views of overlapping evidence
    family_id: str | None = None
    attempt_id: str | None = None
    granularity: str = "item"
    coverage: tuple[int, ...] = ()  # public item rows, empty if unknown


@dataclass(frozen=True, eq=False)
class DirectoryPrefix(Set):
    """Shared immutable view of a fully released prefix of this query's public keys."""
    directory: tuple[str, ...]
    stop: int

    def __iter__(self):
        return islice(self.directory, self.stop)

    def __len__(self):
        return self.stop

    def __contains__(self, key):
        return key in iter(self)

    def issuperset(self, keys):
        return all(k in self for k in keys)

    @classmethod
    def _from_iterable(cls, it):
        return frozenset(it)


@dataclass(frozen=True)
class Group:
    at: float
    delta_days: float              # frozen interval to the next group or cutoff
    events: tuple[Event, ...]
    visible_before: frozenset[str] | DirectoryPrefix


@dataclass(frozen=True)
class Evidence:
    """One private payload. 'student', 'assistant', 'code', 'skill', etc. are channels."""

    answer: int | None = None
    behavior: Tensor | None = None
    fragments: Mapping[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class Query:
    student: str
    key: str
    cutoff: float
    graph: Graph
    targets: tuple[int, ...]       # public assigned positions; no answer mask
    history: tuple[Group, ...]
    base: frozenset[str] = frozenset()

    def __post_init__(self):
        if not self.student or not self.key or not isfinite(self.cutoff) or not self.targets:
            raise ValueError("expected an identified query and non-empty target group")
        size = len(self.graph.items)
        if any(type(x) is not int or not 0 <= x < size for x in self.targets):
            raise ValueError("invalid target index")
        previous = {}
        directory, release_max = None, [float("-inf")]
        for j, group in enumerate(self.history):
            end = self.history[j + 1].at if j + 1 < len(self.history) else self.cutoff
            if (not isfinite(group.at) or not group.at < end or not group.events
                    or not isclose(group.delta_days, end - group.at, abs_tol=1e-9)):
                raise ValueError("expected frozen, ordered, simultaneous groups with audited gaps")
            prefix = group.visible_before
            if isinstance(prefix, DirectoryPrefix):
                if (not 0 <= prefix.stop <= len(previous) or release_max[prefix.stop] >= group.at
                        or (directory is not None and directory is not prefix.directory)):
                    raise ValueError("invalid complete native prefix")
                directory = prefix.directory
            else:
                if any(k not in previous or previous[k].released >= group.at for k in prefix):
                    raise ValueError("native prefix contains unavailable history")
                if any(not prefix.issuperset(previous[k].requires) for k in prefix):
                    raise ValueError("native prefix lacks required context")
            for e in group.events:
                if (not e.key or not e.source or e.key in previous
                        or not group.at <= e.released < self.cutoff):
                    raise ValueError("duplicate or unreleased root")
                if e.item is not None and (type(e.item) is not int or not 0 <= e.item < size):
                    raise ValueError("invalid historical item")
                if e.source == "answer" and e.item is None:
                    raise ValueError("missing answer anchor")
                if (e.granularity not in ("item", "shared")
                        or any(type(x) is not int or not 0 <= x < size for x in e.coverage)):
                    raise ValueError("invalid evidence coverage")
                if e.item in self.targets or set(e.coverage).intersection(self.targets):
                    raise ValueError("acquisition candidate repeats a target item")
                if not set(e.requires).issubset(group.visible_before):
                    raise ValueError("prerequisite must be legal at the event time")
                previous[e.key] = e
                release_max.append(max(release_max[-1], e.released))
        if directory is not None and tuple(previous) != directory:
            raise ValueError("native directory order mismatch")
        if not self.base.issubset(previous):
            raise ValueError("base outside legal history")
        # Release may be delayed. A companion from a later *occurrence* would
        # need a different replay contract and cannot silently become a new write.
        anchors, response_at, companion_at = {}, {}, {}
        for group in self.history:
            for e in group.events:
                if e.attempt_id is None:
                    continue
                if (not e.attempt_id or e.item is None or e.granularity != "item"
                        or anchors.setdefault(e.attempt_id, e.item) != e.item):
                    raise ValueError("invalid attempt anchor")
                if e.source == "answer":
                    if e.attempt_id in response_at:
                        raise ValueError("multiple answers for one attempt")
                    response_at[e.attempt_id] = group.at
                elif e.source in {"behavior", "confidence"}:
                    companion_at[e.attempt_id] = group.at
        if any(t > response_at.get(a, float("inf")) for a, t in companion_at.items()):
            raise ValueError("auxiliary occurred after its answer")
        families = {}
        for e in previous.values():
            if e.family_id is not None:
                info = (e.key in self.base, e.attempt_id, e.item)
                if not e.family_id or families.setdefault(e.family_id, info) != info:
                    raise ValueError("inconsistent family partition or anchor")
            if e.key in e.excludes or any(k not in previous or e.key not in previous[k].excludes
                                          for k in e.excludes):
                raise ValueError("exclusions must be symmetric and refer to other roots")
            if set(e.requires).intersection(e.excludes):
                raise ValueError("contradictory evidence dependencies")
        self.validate_view(self.base)

    @property
    def entries(self) -> dict[str, Event]:
        return {e.key: e for g in self.history for e in g.events}

    def validate_view(self, keys):
        entries = self.entries
        seen = frozenset(keys)
        if not self.base <= seen <= entries.keys():
            raise ValueError("visible roots inconsistent with query")
        for key in seen:
            if not seen.issuperset(entries[key].requires) or seen.intersection(entries[key].excludes):
                raise ValueError("incompatible or incomplete visible evidence")

    def candidates(self, keys) -> tuple[Event, ...]:
        seen = frozenset(keys)
        self.validate_view(seen)
        return tuple(e for e in self.entries.values()
                     if e.key not in seen and seen.issuperset(e.requires)
                     and not seen.intersection(e.excludes))
