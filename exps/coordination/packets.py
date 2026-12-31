"""Read-only adapter for frozen RMFKT tensors. No raw records or clock construction."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import torch

from models.rmfkt import Evidence, Event, Graph, Group, Query
from .cohort import FrozenQuery, validate_cohort, validate_ednet_pair


def digest(data):
    return sha256(data).hexdigest()


def _development_root(root):
    """Keep a legacy queries/ argument usable after flattening its dataset directory."""
    path = Path(root)
    if path.name == "queries" and not path.exists() and (path.parent / "queries.zip").is_file():
        path = path.parent
    return path.resolve()


def _content(root, relative, checksum):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("file outside the frozen package")
    data = path.read_bytes()
    if digest(data) != checksum:
        raise ValueError("frozen file digest mismatch")
    return data


@dataclass(frozen=True)
class Index:
    student: str
    key: str
    observed: int
    file: str
    sha256: str
    cutoff: float
    menu: list
    targets: list

    def public(self):
        return FrozenQuery(self.student, self.key, tuple(self.menu), tuple(self.targets),
                           self.cutoff, self.observed)


def _index(rows, students):
    entries = tuple(Index(**r) for r in rows)
    seen = set()
    coverage = set()
    for r in entries:
        if (type(r.observed) is not int or not 0 <= r.observed <= len(r.targets)
                or not r.targets or len(set(r.menu)) != len(r.menu)
                or not isinstance(r.key, str) or not r.key or (r.student, r.key) in seen):
            raise ValueError("invalid or duplicate query in frozen index")
        seen.add((r.student, r.key))
        if r.observed:
            coverage.add(r.student)
    if not seen or coverage != set(students) or {s for s, _ in seen} != set(students):
        raise ValueError("query roles or score coverage disagree with roster")
    return entries


def _decode(data, row, device):
    obj = torch.load(BytesIO(data), weights_only=True, map_location=device)
    raw = dict(obj["query"])
    graph = Graph(**raw.pop("graph"))
    history = tuple(Group(g["at"], g["delta_days"], tuple(
        Event(**{**e, "requires": tuple(e.get("requires", ())),
                 "excludes": tuple(e.get("excludes", ()))}) for e in g["events"]),
        frozenset(g["visible_before"])) for g in raw.pop("history"))
    raw["base"] = frozenset(raw.get("base", ()))
    raw["targets"] = tuple(raw["targets"])
    query = Query(**raw, graph=graph, history=history)
    labels = obj["labels"]
    if (query.student != row.student or query.key != row.key or query.cutoff != row.cutoff
            or [int(graph.items[i]) for i in query.targets] != row.targets
            or [k for k in query.entries if k not in query.base] != row.menu
            or set(obj["store"]) != set(query.entries)
            or labels.shape != (len(query.targets),) or labels.is_complex()
            or not ((labels == 0) | (labels == 1) | labels.isnan()).all()
            or int((~labels.isnan()).sum()) != row.observed):
        raise ValueError("query, directory, targets or label coverage differ from frozen index")
    return query, {k: Evidence(**v) for k, v in obj["store"].items()}, labels


class Package:
    """Only public metadata for the sealed split is present during development."""

    def __init__(self, root, *, peer=None, extension=None, graph_mode="legacy"):
        self.root = _development_root(root)
        if peer is not None:
            peer = _development_root(peer)
        data = (self.root / "manifest.json").read_bytes()
        manifest = json.loads(data)
        self.dataset = manifest["dataset"]
        if graph_mode not in ("legacy", "public", "statistics", "population"):
            raise ValueError("unknown graph mode")
        if graph_mode != "legacy" and extension is None:
            raise ValueError("graph modes require a frozen partition extension")
        if graph_mode in ("statistics", "population") and self.dataset != "eda":
            raise ValueError("as-of population graphs require the verified EDA clock")
        self.graph_mode = graph_mode
        self.scope = manifest["scope"]
        if (manifest["collection"] != "rmfkt" or manifest["format"] != "rmfkt-query-1"
                or self.dataset not in ("ednet-kt3", "ednet-kt4", "eda", "eedi")
                or (self.dataset == "eda") != (self.scope == "eda")
                or (self.dataset == "eedi") != (self.scope == "eedi")
                or set(manifest["queries"]) != {"fit", "validation"}):
            raise ValueError("invalid development package or forbidden role")
        self.roster = manifest["roster"]
        self.counts = validate_cohort(self.roster, scope=self.scope)["counts"]
        self.model = manifest["model"]
        self.test_digest = manifest["sealed_index_sha256"]
        self.identity = {"manifest": digest(data), "scope": self.scope}
        self.peer = None
        self.storage = None
        if manifest.get("storage") == "student-prefix-v1":
            from .prefix_packets import PrefixStorage
            self.storage = PrefixStorage(self, manifest, peer, extension)
            return
        if extension is not None:
            raise ValueError("an extension requires student-prefix-v1 storage")
        if "storage" in manifest:
            raise ValueError("unsupported query storage")
        self.indices = {r: _index(rows, self.roster[r]) for r, rows in manifest["queries"].items()}
        if self.scope == "main":
            if peer is None:
                raise ValueError("paired EdNet requires the other public manifest")
            other = (Path(peer) / "manifest.json").read_bytes()
            p = json.loads(other)
            if (p["scope"] != "main" or p["format"] != manifest["format"]
                    or p["collection"] != "rmfkt" or set(p["queries"]) != {"fit", "validation"}
                    or {p["dataset"], self.dataset} != {"ednet-kt3", "ednet-kt4"}):
                raise ValueError("expected the paired EdNet version")
            rows = (_index(p["queries"][r], p["roster"][r]) for r in ("fit", "validation"))
            validate_ednet_pair(self.roster, p["roster"],
                                (i.public() for group in self.indices.values() for i in group),
                                (i.public() for group in rows for i in group))
            self.identity["peer"] = digest(other)
            self.peer = p["sealed_index_sha256"]
        elif peer is not None:
            raise ValueError("peer manifests apply only to the paired main experiment")
        checks = [self.test_digest] + ([self.peer] if self.scope == "main" else [])
        if any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in checks):
            raise ValueError("invalid sealed index digest")

    def development(self, role):
        if role not in ("fit", "validation"):
            raise ValueError("sealed test cannot enter development")
        if self.storage is not None:
            return self.storage.development(role)
        return Split(self.root, self.indices[role])

    def sealed(self, root, *, peer=None, extension=None):
        if self.storage is not None:
            return self.storage.sealed(root, peer, extension)
        if extension is not None:
            raise ValueError("sealed extension requires a bound development extension")
        directory = Path(root).resolve()
        rows = _index(json.loads(_content(directory, "index.json", self.test_digest)),
                      self.roster["test"])
        if self.scope == "main":
            if peer is None:
                raise ValueError("paired final test requires both sealed indices")
            other = _index(json.loads(_content(Path(peer).resolve(), "index.json", self.peer)),
                           self.roster["test"])
            validate_ednet_pair(self.roster, self.roster, (i.public() for i in rows),
                                (i.public() for i in other), query_roles=("test",))
        return Split(directory, rows)


@dataclass(frozen=True)
class Split:
    root: Path
    rows: tuple[Index, ...]

    def read(self, idx, device):
        if type(idx) is not int or not 0 <= idx < len(self.rows):
            raise IndexError("query outside frozen split")
        row = self.rows[idx]
        return _decode(_content(self.root, row.file, row.sha256), row, device)
