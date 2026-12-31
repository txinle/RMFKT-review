"""Development-only RMFKT metrics and recoverable stage journal."""

import json
import math
from pathlib import Path
import random
import re

import numpy as np
import torch

from exps.coordination.reporting import _inline
_FIELDS = dict(nll="loss", marg="marginal_nll", auc="auc", macro_auc="student_macro_auc",
               acc="accuracy", f1="f1", rmse="rmse", brier="brier", ece="ece",
               dep="dependency_gain", gain="initial_gain")


def _metrics(report):
    if not math.isfinite(report["loss"]):
        raise ValueError("non-finite joint NLL")
    return {key: report.get(field) for key, field in _FIELDS.items()}


from exps.coordination.scan_store import load_checkpoint, save_checkpoint, write_text
from metrics.rmfkt_report import scan_report


def _midrank(x):
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - .5 * counts)[index]


def _corr(x, y):
    """Spearman correlation over queries with both measurements."""
    valid = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return None
    return float(np.corrcoef(_midrank(x), _midrank(y))[0, 1])


def summarize(batches, seconds, *, student_losses=None):
    """Student-equal NLL and cost, with pooled diagnostics for all queries."""
    report = scan_report(batches, seconds)
    if student_losses is not None:
        student_losses.update(report["_student_losses"])
    if report["loss"] is None:
        raise ValueError("validation needs observed targets")
    _, owners = np.unique([s for b in batches for s in b["student"]], return_inverse=True)
    scored = np.concatenate([(b["target_mask"] & ~b["labels"].isnan()).any(1).numpy()
                             for b in batches])
    counts = np.bincount(owners[scored])

    def field(key, *, optional=False):
        x = np.concatenate([b[key].numpy() for b in batches]).astype(float)
        if x.shape != owners.shape or np.isinf(x).any() or (not optional and np.isnan(x).any()):
            raise ValueError(f"invalid query diagnostic {key}")
        return x

    def student_mean(x):
        total = np.bincount(owners[scored], weights=x[scored])
        return float((total[counts > 0] / counts[counts > 0]).mean())

    reads, cost, stopped = field("reads"), field("cost"), field("voluntary")
    entropy, variance = field("entropy0"), field("variance1", optional=True)
    switch, tv = field("switch", optional=True), field("tv", optional=True)
    sources = np.concatenate([b["source_reads"].numpy() for b in batches])
    if (sources.ndim != 2 or sources.shape[0] != len(reads) or (sources < 0).any()
            or not np.equal(sources, np.floor(sources)).all() or not np.equal(sources.sum(1), reads).all()
            or (cost < 0).any() or not np.isin(stopped, [0, 1]).all()):
        raise ValueError("inconsistent acquisition counts or cost")
    exhausted = (reads == field("available")) & (stopped == 0)
    variance[reads == 0] = np.nan
    source_reads = sources.sum(0).astype(int)
    return dict(
        **_metrics(report), ap=report["ap"], groups=report["groups"],
        scored_groups=report["scored_groups"], observed=report["observed"],
        students=report["students"], scored_students=report["scored_students"],
        available=report["available"], mean_cost=float(cost.mean()),
        exhausted=int(exhausted.sum()), budget_exhausted=int((~exhausted & (stopped == 0)).sum()),
        reads=student_mean(reads), cost=student_mean(cost), mean_reads=report["mean_reads"],
        read_histogram=np.bincount(reads.astype(int)).tolist(),
        source_reads=source_reads.tolist(),
        source_fraction=(source_reads / report["reads"]).tolist() if report["reads"] else None,
        stop_rate=float(stopped.mean()), entropy_reads_corr=_corr(entropy, reads),
        entropy_stop_corr=_corr(entropy, stopped), variance_reads_corr=_corr(variance, reads),
        switch_rate=float(np.nanmean(switch)) if np.isfinite(switch).any() else None,
        tv=float(np.nanmean(tv)) if np.isfinite(tv).any() else None,
        switch_groups=int(np.isfinite(switch).sum()), tv_groups=int(np.isfinite(tv).sum()),
        sec=seconds)


def calibrate(uniform, recency):
    """Use the larger gain and its own achieved reads, retaining both estimates."""
    for gain, reads in (uniform, recency):
        if not (math.isfinite(gain) and math.isfinite(reads)) or reads < 0 or (gain > 0 and not reads):
            raise ValueError("invalid fit gain or reads")
    source = "uniform" if uniform[0] >= recency[0] else "recency"
    gain, reads = uniform if source == "uniform" else recency
    delta = gain / reads if reads else None
    if delta is not None and not math.isfinite(delta):
        raise ValueError("invalid gain per read")
    if gain > 0:
        grid = [0., .25 * delta, .75 * delta]
    else:
        source, grid = "fallback", [0., .0005, .0015]
    result = dict(calibration_source=source, lambdas=grid, delta=delta, fit_gain=gain, fit_reads=reads,
                  uniform_gain=uniform[0], uniform_reads=uniform[1],
                  recency_gain=recency[0], recency_reads=recency[1])
    result["calibration_split"] = "fit"
    return result


def _rng():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def _restore(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])


def _public(value, key=None):
    # Calibrated penalties are settings, sometimes much smaller than 1e-5.
    if key in ("config", "lambda", "lambdas", "delta", "penalty"):
        return json.dumps(value, allow_nan=False)
    if key == "inference_sec":
        return _inline(value, "sec")
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {_public(v, k)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_public(v) for v in value) + "]"
    return _inline(value, key)


class Journal:
    """last.pt is authoritative. Public rows and the winning epoch can be repaired."""

    def __init__(self, root, run, dataset, config):
        if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", name)
               or name.endswith(".") for name in (run, dataset)):
            raise ValueError("invalid run or dataset")
        root = Path(root).resolve()
        self.folder = root / "results" / run
        self.path = self.folder / dataset / "result.json"
        private = root / "runs" / run
        self.last = private / dataset / "last.pt"
        self.winner = private / dataset / "best.pt"
        for path in (self.path, self.last, self.winner):
            if path.resolve() != path:
                raise ValueError("output paths must stay inside the original run")
        self.header = dict(run=run, dataset=dataset, model="RMFKT", config=config)
        self.rows = []
        self.best = self.summary = None
        self.gates = None
        self.score = math.inf

    def _read(self, path):
        saved = load_checkpoint(path)
        if saved["header"] != self.header:
            raise ValueError("resume requires the original run, dataset and settings")
        return saved

    def _save_best(self, state):
        if "winners" in state:
            # A composite winning network has no matching single optimizer state.
            state = dict(stage=state["stage"], network=state["winners"], selected=state["selected"],
                         archive=state["archive"], summary=state["summary"])
        save_checkpoint(self.winner, dict(header=self.header, row=self.best, state=state))

    def load_best(self):
        if not self.winner.exists():
            return None
        saved = self._read(self.winner)
        if self.best is not None and saved["row"] != self.best:
            raise ValueError("best checkpoint disagrees with validation history")
        return saved["state"]

    def load_last(self):
        if not self.last.exists():
            return None
        data = self._read(self.last)
        self.rows, self.best, self.score = data["rows"], data["best"], data["score"]
        self.summary = data["summary"]
        self.gates = data["state"].get("summary", {}).get("m3_gates")
        if "winners" in data["state"] or self.best == self.rows[-1]:
            self._save_best(data["state"])
        elif not self.winner.exists():
            raise ValueError("missing best checkpoint")
        self._publish()
        _restore(data["rng"])
        return data["state"]

    def publish_gates(self, gates):
        """Expose the selected predictor while the downstream stages are running."""
        self.gates = gates
        self._publish()

    def log(self, line):
        path = self.last.parent.parent / "logs" / f"{self.header['dataset']}.log"
        if path.resolve() != path:
            raise ValueError("log must stay inside the original run")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as out:
            print(line, file=out, flush=True)
        print(line, flush=True)

    def _publish(self):
        # Each stage starts its own epoch numbering. Keep one JSON line per row.
        rows = ",\n".join("    " + _public(row) for row in self.rows)
        summary = self.summary
        if summary is None and self.gates is not None:
            summary = dict(complete=False, m3_gates=self.gates)
        obj = dict(**self.header, epochs=self.rows, summary=summary, best_val=self.best,
                   last_val=self.rows[-1], test=None)
        fields = []
        for k, v in obj.items():
            if k == "epochs":
                encoded = "[\n" + rows + "\n  ]"
            else:
                encoded = _public(v, k)
            fields.append(f'  "{k}": {encoded}')
        write_text(self.path, "{\n" + ",\n".join(fields) + "\n}\n")

    def record(self, row, state, score):
        composite = row["stage"] == "imitation" and "winners" in state
        if self.summary is not None or (not composite and not math.isfinite(score)):
            raise ValueError("invalid score or completed journal")
        stage, epoch = row["stage"], row["epoch"]
        if any(r["stage"] == stage for r in self.rows):
            if self.rows[-1]["stage"] != stage or self.rows[-1]["epoch"] >= epoch:
                raise ValueError("duplicate or out-of-order stage and epoch")
        if not self.rows and (self.last.exists() or self.winner.exists() or self.path.exists()):
            raise ValueError("run already exists, resume explicitly")
        _public(row)
        if composite:
            selected = row["selected"]
            improved = any(v["epoch"] == epoch for v in selected.values())
            self.best = dict(stage=stage, selected=selected)
            self.score = None
        else:
            improved = self.best is None or self.best["stage"] != stage or score < self.score
            if improved:
                self.best, self.score = row, score
        self.rows.append(row)
        save_checkpoint(self.last, dict(header=self.header, rows=self.rows, best=self.best,
                                        score=self.score, state=state, rng=_rng(), summary=None))
        if improved:
            self._save_best(state)
        self._publish()
        val = row["val"]
        train = "NA" if row["train_nll"] is None else f"{row['train_nll']:.5f}"
        train_metric = f"train_ce={row['train_ce']:.5f}" if "train_ce" in row else f"train={train}"
        line = (f"[{self.header['dataset']} | {stage} | Ep {epoch:02d}] "
                f"{train_metric} val={val['nll']:.5f} "
                f"cost={val['cost']:.5f} | {row['sec']:.2f}s" + (" *BEST" if improved else ""))
        if "critic_warmup" in row:
            kl = row["mean_kl_read"]
            kl_text = "NA" if kl is None else f"{kl:.5f}"
            line += f" critic_warmup={row['critic_warmup']} mean_kl_read={kl_text}"
        if "kl_coef" in row and not row["critic_warmup"]:
            line += (f" kl_coef={row['kl_coef']:.5f} beta_read={row['beta_read']:.5f}"
                     f" beta_stop={row['beta_stop']:.5f}")
        if stage == "warmup" and "lengths" in row:
            line += f" score={score:.5f}"
            for k in (0, self.header["config"]["budget"]):
                point = row["lengths"][str(k)]
                line += f" K={k}"
                for key in ("nll", "marg", "auc", "macro_auc", "ece"):
                    value = point[key]
                    line += f" {key}=" + ("NA" if value is None else f"{value:.5f}")
        self.log(line)
        return improved

    def finish(self, summary, *, archive=None):
        _public(summary)
        data = self._read(self.last)
        self.summary = data["summary"] = summary
        if archive is not None:
            data["state"]["archive"] = archive
        save_checkpoint(self.last, data)
        self._publish()
