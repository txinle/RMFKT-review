"""Frozen public fit and validation tables for adaptive acquisition."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from exps.coordination.packets import Package
PEERS = {"ednet_kt3": "ednet_kt4", "ednet_kt4": "ednet_kt3"}

from exps.coordination.scan_data import pack, preload, windows
DATASETS = ("eda", "eedi", "ednet_kt3", "ednet_kt4")


# Other packed tensors index shared events, graph nodes or scan segments.
QUERY_FIELDS = ("seen", "menu", "index", "candidate_index", "candidate_menu",
                "policy_nodes", "targets", "labels", "nodes", "sign", "tail", "shared",
                "cutoff_day", "policy_tail", "end", "policy_end", "edit")


def query_rows(b, rows):
    return {**b, **{key: b[key].index_select(0, rows) for key in QUERY_FIELDS if key in b}}


def _prefetch(source, device):
    """One ordered host window ahead. Worker threads never sample or transfer to CUDA."""
    def build():
        for b, w, owners in source:
            yield {k: v.pin_memory() for k, v in b.items()}, w.pin_memory(), owners
    ready = build()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, ready, None)
        while (current := pending.result()) is not None:
            pending = pool.submit(next, ready, None)
            b, w, owners = current
            yield ({k: v.to(device, non_blocking=True) for k, v in b.items()},
                   w.to(device, non_blocking=True), owners)


class Development:
    def __init__(self, root, dataset, base_ratio, device, seed, episode_batch,
                 response_batch, students_per_batch):
        if dataset not in DATASETS or isinstance(base_ratio, bool) or base_ratio not in (0., .1):
            raise ValueError("invalid dataset or development base ratio")
        root = Path(root)
        data = root / "data"
        package = Package(data / dataset, graph_mode="public",
                          peer=data / PEERS[dataset] if dataset in PEERS else None,
                          extension=root / "data_process/work/rmfkt-interface-v1" / dataset)
        if package.dataset.replace("-", "_") != dataset:
            raise ValueError("unexpected dataset identity")
        self.spec = package.model
        self.device, self.seed = torch.device(device), seed
        self.episode_batch, self.response_batch = episode_batch, response_batch
        self.students_per_batch = students_per_batch
        fit = package.development("fit")
        self.graph = fit.extension.graph(fit.graph, fit.rows[0].file, "cpu")
        self.fit = preload(fit, self.graph, self.spec, base_ratio=base_ratio)
        self._validation_split = package.development("validation")
        self.validation = preload(self._validation_split, self.graph, self.spec, base_ratio=base_ratio)
        self._full = None

    def fit_ess_r(self):
        """Kish ESS of observed fit responses under the student-equal objective."""
        if not self.fit:
            raise ValueError("fit ESS requires fit students")
        squared_mass = 0.
        for table in self.fit:
            counts = (~np.isnan(table["labels"])).sum(1)
            counts = counts[counts > 0]
            if not len(counts):
                raise ValueError("a fit student has no scorable queries")
            # Each query contributes n copies of 1 / (N_stu * Q_s * n).
            squared_mass += np.reciprocal(counts.astype(np.float64)).sum() / (len(self.fit) * len(counts))**2
        # Every student has weight 1 / N_stu, so sum(w) = 1.
        return float(1. / squared_mass)

    def fit_item_weights(self):
        """Sum student-equal response weights by item, including repeated targets."""
        if not self.fit:
            raise ValueError("item weights require fit students")
        weights = np.zeros(len(self.graph.links), dtype=np.float64)
        for table in self.fit:
            observed = ~np.isnan(table["labels"])
            counts = observed.sum(1)
            queries = np.count_nonzero(counts)
            if not queries:
                raise ValueError("a fit student has no scorable queries")
            rows, slots = np.nonzero(observed)
            targets = table["targets"][rows, slots]
            if (targets < 0).any():
                raise ValueError("observed fit answer has no target")
            np.add.at(weights, targets, 1. / (len(self.fit) * queries * counts[rows]))
        return torch.from_numpy(weights)

    def batches(self, role, epoch=0, *, training=False, warmup=False, full=False):
        source = self._host_batches(role, epoch, training=training, warmup=warmup, full=full)
        if self.device.type == "cuda":
            yield from _prefetch(source, self.device)
        else:
            yield from source

    def _host_batches(self, role, epoch=0, *, training=False, warmup=False, full=False):
        if role not in ("fit", "validation") or (training and role != "fit") or (full and role != "validation"):
            raise ValueError("only fit training and development validation are permitted")
        tables = self.fit if role == "fit" else self.validation
        if full:
            if self._full is None:
                self._full = preload(self._validation_split, self.graph, self.spec, base_ratio=1.)
            tables = self._full
        # Keep missing-only groups for cost reporting. No optimizer window
        # allocates loss to a query without observed targets.
        observed = [(~np.isnan(t["labels"])).sum(1) for t in tables]
        indices = [np.flatnonzero(n) if training else np.arange(len(n)) for n in observed]
        sizes = list(map(len, indices))
        if training and not all(sizes):
            raise ValueError("a fit student has no scorable queries")
        by_answer = warmup and training
        counts = [n[ix].tolist() for n, ix in zip(observed, indices)] if by_answer else None
        groups = windows(sizes, self.episode_batch, self.students_per_batch,
                         self.seed + epoch if training else self.seed, counts=counts,
                         response_batch=self.response_batch if by_answer else None)
        total = sum(map(sum, counts)) if by_answer else sum(sizes)
        offsets = np.cumsum([0] + [len(table["targets"]) for table in tables])
        for window in groups:
            parts = [(tables[s], indices[s][ids]) for s, ids in window]
            owners = [t["student"] for t, ids in parts for _ in ids]
            # Whole episodes share one student weight. For predictor warmup,
            # apply scan_train's response scale using the actual window mass.
            mass = (sum(sum(counts[s][j] for j in ids) for s, ids in window)
                    if by_answer else len(owners))
            weights = np.concatenate([
                np.full(len(ids), total / (len(tables) * sizes[s] * mass), np.float32)
                for s, ids in window])
            b = pack(parts, "cpu")
            # A split-local ordinal is stable under fit-window shuffling and repacking.
            b["query_id"] = torch.from_numpy(np.concatenate([offsets[s] + indices[s][ids]
                                                            for s, ids in window]))
            yield b, torch.from_numpy(weights), owners
