"""Explicit, versioned development sidecars. Only frozen coordinates are decoded here."""
from dataclasses import replace
from functools import lru_cache
import gzip
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .packets import _content, digest

VERSION = "rmfkt-interface-v1"
PARTITION = "rmfkt-coverage-v1-release-pairs"
TRANSFORM = "split-response-v1-student-equal-v1"
ASOF_VERSION = "rmfkt-eda-fit-base-strict-before-exclude-owner-v1"


def project(obj, side):
    """Map public keys and private payloads separately, preserving the original source rows."""
    raw = obj["events"]
    if (side["student"] != obj["student"] or len(side["units"]) != len(raw)
            or len(side["native"]) != len(obj["groups"]) or len(side["menus"]) != len(obj["queries"])):
        raise ValueError("extension axes differ from original shard")
    events, metadata, origins = [], [], []
    for i, (event, unit) in enumerate(zip(raw, side["units"], strict=True)):
        group, key, kind, release, item, y, features = event
        family, coverage, split = unit
        if split != (kind == "answer" and features is not None) or not family:
            raise ValueError("invalid response split or missing family")
        metadata.append(dict(family_id=family, attempt_id=family if item is not None else None,
                             granularity="item" if item is not None else "shared",
                             coverage=tuple(coverage)))
        origins.append(i)
        if split:
            events.append([group, key, kind, release, item, y, None])
            events.append([group, key + ":behavior", "behavior", release, item, None, features])
            metadata.append(metadata[-1])
            origins.append(i)
        else:
            events.append(event)
    groups = [[g[0], mask, g[2]] for g, mask in zip(obj["groups"], side["native"], strict=True)]
    queries = [[*q[:4], menu, *q[5:]] for q, menu in zip(obj["queries"], side["menus"], strict=True)]
    base = int(side["base"], 16)
    if base < 0 or base.bit_length() > len(events):
        raise ValueError("invalid base partition bitmap")
    return dict(student=obj["student"], groups=groups, queries=queries, events=events,
                metadata=metadata, origins=origins, base_mask=base)


class Interface:
    def __init__(self, package, manifest, root):
        self.root = Path(root).resolve()
        self.statistics_root = self.root
        data = (self.root / "manifest.json").read_bytes()
        spec = json.loads(data)
        if (spec["version"] != VERSION or spec["partition"] != PARTITION
                or spec["transform"] != TRANSFORM or spec["dataset"] != package.dataset
                or spec["source"] != package.identity or set(spec["roles"]) != {"fit", "validation"}
                or manifest["same_item"] != "exclude_all_target_items"):
            raise ValueError("incompatible extension or source identity")
        parent = package.root.parent / "manifest.json"
        if spec["root_sha256"] is not None and digest(parent.read_bytes()) != spec["root_sha256"]:
            raise ValueError("extension root manifest mismatch")
        self.shards = {}
        for role, index in manifest["queries"].items():
            entries = spec["roles"][role]
            if len(entries) != len(index):
                raise ValueError("incomplete extension roster")
            for j, (entry, src) in enumerate(zip(entries, index, strict=True)):
                if (entry["student"], entry["file"], entry["source_sha256"]) != (
                        src["student"], src["file"], src["sha256"]):
                    raise ValueError("extension role or source shard mismatch")
                self.shards[src["file"]] = (entry, j if role == "fit" else -1)
        self.stats = spec["statistics"]
        if len(self.stats) != len(manifest["queries"]["fit"]) + 1:
            raise ValueError("incomplete leave-one-out statistics")
        package.identity["extension"] = digest(data)
        self.source = package.identity.copy()
        self.mode = package.graph_mode
        self.asof = None
        if self.mode != "legacy":
            package.identity["graph_mode"] = self.mode
        if self.mode in ("statistics", "population"):
            data = (self.root / "asof" / "manifest.json").read_bytes()
            window = json.loads(data)
            if (window["version"] != ASOF_VERSION or window["source"] != self.source
                    or set(window["views"]) != set(self.shards)):
                raise ValueError("incompatible as-of extension")
            self.asof = window["views"]
            package.identity["asof"] = digest(data)

    def test_view(self, package, index, root):
        """Validate the sealed input against its frozen index after training."""
        sealed = object.__new__(Interface)
        sealed.root = Path(root).resolve()
        path = sealed.root / "manifest.json"
        if not path.is_file() or path.is_symlink():
            raise ValueError("invalid sealed data directory")
        spec = json.loads(path.read_bytes())
        if (spec["version"] != VERSION or spec["partition"] != PARTITION
                or spec["transform"] != TRANSFORM or spec["source"] != self.source
                or spec["test_index"] != package.test_digest or spec["role"] != "test"
                or len(spec["shards"]) != len(index)):
            raise ValueError("incompatible sealed extension")
        sealed.shards = {}
        for j, (entry, src) in enumerate(zip(spec["shards"], index, strict=True)):
            if ((entry["student"], entry["file"], entry["source_sha256"]) !=
                    (src["student"], f"test/{j:05d}.json.gz", src["sha256"])
                    or src["file"] != entry["file"]):
                raise ValueError("incorrect sealed role or shard mapping")
            sealed.shards[src["file"]] = (entry, -1)
        sealed.statistics_root, sealed.stats = self.root, self.stats
        sealed.mode, sealed.asof = self.mode, None
        if self.asof is not None:
            window = spec.get("asof", {})
            if (window.get("development") != package.identity["asof"]
                    or set(window.get("views", {})) != set(sealed.shards)):
                raise ValueError("incompatible sealed as-of extension")
            sealed.asof = window["views"]
        return sealed

    def apply(self, obj, file, sha):
        entry, _ = self.shards[file]
        if entry["source_sha256"] != sha or entry["student"] != obj["student"]:
            raise ValueError("wrong extension shard")
        body = _content(self.root, file, entry["sha256"])
        return project(obj, json.loads(gzip.decompress(body)))

    @lru_cache(maxsize=8)
    def graph(self, graph_loader, file, device):
        if self.mode == "public":
            graph = graph_loader(device)
            if any(t is not None for t in (graph.item_stats, graph.kc_stats,
                                           graph.population_stats, graph.population_edges)):
                raise ValueError("public graph contains population data")
            return graph
        if self.mode != "legacy":
            raise ValueError("as-of graph requires an exact query")
        _, index = self.shards[file]
        raw = _content(self.statistics_root, f"stats/{index}.npz", self.stats[index])
        with np.load(BytesIO(raw), allow_pickle=False) as stats:
            values = {k: torch.from_numpy(stats[k]).to(device)
                      for k in ("item_stats", "kc_stats", "population_stats")}
        return replace(graph_loader(device), **values)

    @lru_cache(maxsize=8)
    def snapshot(self, graph_loader, row, cutoff, device):
        """Decode a committed view. No online cutoff filtering or feature construction."""
        entry, owner = self.shards[row.file]
        key, when, sha = self.asof[row.file][row.number]
        if row.student != entry["student"] or row.key != key or when != cutoff:
            raise ValueError("as-of query or cutoff mismatch")
        raw = _content(self.root, f"asof/{row.file}/{row.number}.npz", sha)
        with np.load(BytesIO(raw), allow_pickle=False) as frozen:
            values = {name: torch.from_numpy(frozen[name]).to(device)
                      for name in ("item_stats", "kc_stats", "population_stats")}
            if self.mode == "population":
                edges = torch.from_numpy(frozen["population_edges"])
                if (edges[0] >= len(self.stats) - 1).any() or (edges[0] == owner).any():
                    raise ValueError("invalid or self-referential fit student edge")
                values["population_edges"] = edges.to(device)
        return replace(graph_loader(device), **values)
