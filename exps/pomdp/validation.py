"""Seeded development-only acquisition curves and fit calibration."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from .warmup import prefix_actions
from .episode import _step, collect, prepare_window
from .planning import DEFAULT_TOP_M
from .report import summarize


class ValidationCache:
    """Keep immutable inference banks for fixed validation windows within a byte limit."""

    def __init__(self, data, model, scorer, limit_bytes=128 * 1024**2, *, planning=False):
        self.data, self.model, self.scorer = data, model, scorer
        self.limit_bytes = limit_bytes
        self.planning = planning
        self.entries = {}
        self.rejected = set()
        self.bytes = 0
        self.versions = None
        self.graph = None
        self.storage = set()

    def bind(self, data, model, scorer):
        if (data is not self.data or model is not self.model or scorer is not self.scorer
                or model.training or any(p.requires_grad for p in model.parameters())):
            raise ValueError("validation cache requires its frozen predictor and original inputs")
        versions = tuple(t._version for module in (model, scorer)
                         for t in (*module.parameters(), *module.buffers()))
        if versions != self.versions:
            self.versions = versions
            self.entries.clear()
            self.rejected.clear()
            self.storage.clear()
            self.bytes = 0
            graph = model.public_graph()
            buffers = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in graph}
            self.graph = None
            if sum(buffers.values()) <= self.limit_bytes:
                self.graph = graph
                self.storage.update(buffers)
                self.bytes = sum(buffers.values())

    def prepare(self, ordinal, b):
        if ordinal in self.entries:
            return self.entries[ordinal]
        bank, p = prepare_window(self.model, self.scorer, b, self.graph, planning=self.planning)
        if ordinal not in self.rejected:
            bank["initial_step"] = _step(self.model, self.scorer, b, bank, [], p, True)
            stack, storage = [bank, p], {}
            while stack:
                x = stack.pop()
                if isinstance(x, dict):
                    stack.extend(x.values())
                elif isinstance(x, tuple):
                    stack.extend(x)
                elif isinstance(x, torch.Tensor):
                    buf = x.untyped_storage()
                    storage[buf.data_ptr()] = buf.nbytes()
            size = sum(n for addr, n in storage.items() if addr not in self.storage)
            if self.bytes + size <= self.limit_bytes:
                self.entries[ordinal] = (bank, p)
                self.storage.update(storage)
                self.bytes += size
            else:
                self.rejected.add(ordinal)
        return bank, p


@contextmanager
def _evaluation(model, policy, seed):
    """Validation must neither sample dropout nor advance the training stream."""
    modes = [(net, net.training) for net in (model, policy) if net is not None]
    device = model.links.device
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        try:
            for net, _ in modes:
                net.eval()
            yield
        finally:
            for net, training in modes:
                net.train(training)


@torch.no_grad()
def evaluate(data, model, scorer, policy, budget, method, *, cost=0., threshold=0.,
             role="validation", seed=0, cache=None, compact=True, diagnostics=True, top_m=DEFAULT_TOP_M):
    """Aggregate common prefixes; adaptive methods are evaluated at their actual cap."""
    if role not in ("fit", "validation"):
        raise ValueError("only fit and validation are permitted")
    return _evaluate_split(data, model, scorer, policy, budget, method, cost=cost, threshold=threshold,
                           role=role, seed=seed, cache=cache, compact=compact, diagnostics=diagnostics,
                           top_m=top_m)


@torch.no_grad()
def _evaluate_split(data, model, scorer, policy, budget, method, *, role, seed, cost=0., threshold=0.,
                    cache=None, compact=True, diagnostics=True, top_m=DEFAULT_TOP_M, student_losses=None):
    """Score a caller-authorized split. Optionally collect student losses at one prefix in memory."""
    if method not in ("uniform", "recency", "ppo", "imitation_fixed"):
        raise ValueError("unknown acquisition method")
    adaptive = method == "ppo"
    steps = [budget] if adaptive else range(budget+1)
    batches = {k: [] for k in steps}
    start = perf_counter()
    inference = 0.
    with _evaluation(model, policy, seed):
        if cache is not None:
            if role == "fit":
                raise ValueError("fit windows cannot share an evaluation cache")
            cache.bind(data, model, scorer)
        stream = data.batches(role)
        for ordinal, (b, _, owners) in enumerate(stream):
            # Measure the complete batched predictor/selector path, excluding host
            # packing and aggregate reporting. Device events include stream idle gaps.
            gpu = b["targets"].is_cuda
            if gpu:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            else:
                begin = perf_counter()
            trace, out = collect(model, scorer, b, policy, budget, cost,
                                     method=method, top_m=top_m,
                                     threshold=threshold, snapshots=not adaptive,
                                     diagnostics=diagnostics and method == "ppo", compact=compact,
                                     prepared=cache.prepare(ordinal, b) if cache is not None else None)
            snapshots = {budget: out} if adaptive else trace["snapshots"]
            del trace
            if gpu:
                end.record()
            else:
                inference += perf_counter() - begin
            for k in steps:
                batches[k].append(dict(student=owners, **{key: x.cpu() for key, x in snapshots[k].items()}))
            if gpu:
                end.synchronize()
                inference += begin.elapsed_time(end) / 1000
            del snapshots
    elapsed = perf_counter() - start
    result = {}
    for k, rows in batches.items():
        if student_losses is not None and k == student_losses[0]:
            result[k] = summarize(rows, elapsed, student_losses=student_losses[1])
        else:
            result[k] = summarize(rows, elapsed)
    for metrics in result.values():
        metrics["inference_sec"] = inference
    return result


@torch.no_grad()
def measure_gain(data, model, scorer, budget, seed):
    """Share the zero-read prediction across both fit-only endpoint comparisons."""
    owners, endpoints = [], []
    with _evaluation(model, None, seed):
        for b, _, students in data.batches("fit"):
            bank = model.prepare(b)
            initial = model.predict(b, bank, [])
            before = scorer(*initial[:3], b["labels"], b["shared"])[0]
            valid = ((b["targets"] >= 0) & ~b["labels"].isnan()).any(1)
            columns = [valid]
            for method in ("uniform", "recency"):
                actions = prefix_actions(b, budget, method, model.links)
                final = model.predict(b, bank, actions)
                after = scorer(*final[:3], b["labels"], b["shared"])[0]
                columns.extend((before-after, (torch.stack(actions, 1) >= 0).sum(1)))
            endpoints.append(torch.stack(columns, 1).cpu().numpy())
            owners.extend(students)
            del bank, initial, final
    if not endpoints:
        raise ValueError("fit calibration needs observed targets")
    observed, ug, ur, rg, rr = np.concatenate(endpoints).T
    mask = observed.astype(bool)
    if not mask.any():
        raise ValueError("fit calibration needs observed targets")
    _, index, counts = np.unique(np.asarray(owners)[mask], return_inverse=True, return_counts=True)

    def mean(x):
        return float((np.bincount(index, weights=x[mask]) / counts).mean())

    return dict(uniform=(mean(ug), mean(ur)), recency=(mean(rg), mean(rr)))
