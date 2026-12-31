"""Post-epoch RMFKT evaluation with exact tie-aware AUC."""

import math

import numpy as np


_METRICS = ("loss", "marginal_nll", "brier", "dependency_gain")
_BINS = 10


def _ranking(p: np.ndarray, y: np.ndarray) -> tuple[float | None, float]:
    """Compute tie-aware AUC and noninterpolated AP at distinct thresholds."""
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return None, float(pos > 0)
    _, rank, counts = np.unique(p, return_inverse=True, return_counts=True)
    positives = np.bincount(rank, weights=y)
    negatives = counts - positives
    wins = positives @ (np.cumsum(negatives) - .5 * negatives)
    # Descend by whole tied blocks. The new positives at each threshold
    # determine its recall increment, including all examples with that score.
    precision = np.cumsum(positives[::-1]) / np.cumsum(counts[::-1])
    ap = (positives[::-1] @ precision) / pos
    return float(wins / (pos * neg)), float(ap)


def _host_rows(batch):
    """Reduce scores on the host after the device work has finished."""
    labels = batch["labels"].double().numpy()
    target = batch["target_mask"].numpy()
    p = batch["p"].double().numpy()
    if (labels.shape != p.shape or target.shape != p.shape or target.dtype != bool
            or len(batch["student"]) != len(p)):
        raise ValueError("batch axes disagree")
    valid = target & ~np.isnan(labels)
    if not np.isin(labels[valid], (0., 1.)).all():
        raise ValueError("labels must be binary or missing")
    if not ((p[valid] >= 0.) & (p[valid] <= 1.)).all():
        raise ValueError("invalid marginal probabilities")
    count = valid.sum(1)
    n = count.clip(min=1)
    loss = batch["loss"].double().numpy()
    initial = batch["initial"].double().numpy()
    reads = batch["reads"].numpy()
    available = batch["available"].numpy()
    shared = batch["shared"].numpy()
    if any(x.shape != count.shape for x in (loss, initial, reads, available, shared)):
        raise ValueError("expected one value per group")
    if not ((reads >= 0) & (reads <= available)).all():
        raise ValueError("inconsistent read counts")
    for values in (loss, initial):
        scored = values[count > 0]
        if not (np.isfinite(scored) & (scored >= -1e-10)).all():
            raise ValueError("invalid joint NLL")
    prob = np.where(labels == 1., p, 1-p)
    if "marginal_nll" in batch:
        marginal = batch["marginal_nll"].double().numpy()
    else:
        # Keep the probability endpoints exact. A saturated, incorrect
        # prediction requires log-domain scores from the quadrature routine.
        if (prob[valid] <= 0).any():
            raise ValueError("saturated probabilities require a log-domain marginal NLL")
        marginal = -np.log(np.where(valid, prob, 1.)).sum(1) / n
    if not np.isfinite(marginal[count > 0]).all():
        raise ValueError("non-finite marginal NLL")
    brier = np.where(valid, (p-labels)**2, 0.).sum(1) / n
    covered = np.zeros_like(count)
    width = np.zeros_like(count)
    if "interval" in batch:
        lo, hi = batch["interval"].numpy().T
        if not ((0 <= lo) & (lo <= hi) & (hi <= count)).all():
            raise ValueError("invalid correct-count interval")
        correct = np.where(valid, labels, 0.).sum(1)
        covered = (lo <= correct) & (correct <= hi)
        width = hi - lo
    return dict(count=count, loss=loss, initial=initial, marginal_nll=marginal,
                brier=brier, dependency_gain=marginal-loss, shared=shared,
                reads=reads, available=available, covered=covered, width=width,
                missing=target.sum(1)-count, p=p[valid], y=labels[valid])


def scan_report(batches, seconds):
    """Student-equal group scores plus pooled observed-answer diagnostics.

    Include all queries in acquisition costs. The runner must remove the
    private student loss dictionary before writing aggregate results.
    """
    if not batches or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("expected nonempty batches and nonnegative elapsed time")
    rows = [_host_rows(batch) for batch in batches]
    r = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    students, owner = np.unique([s for b in batches for s in b["student"]], return_inverse=True)
    counts = r["count"]
    valid = counts > 0
    multi = counts >= 2
    groups = len(counts)
    reads = int(r["reads"].sum())
    available = int(r["available"].sum())
    student_count = len(students)

    def per_student(key, mask):
        ids = owner[mask]
        n = np.bincount(ids, minlength=student_count)
        total = np.bincount(ids, weights=r[key][mask], minlength=student_count)
        return total[n > 0] / n[n > 0]

    def mean(key, mask):
        values = per_student(key, mask)
        return float(values.mean()) if len(values) else None

    names = students[np.unique(owner[valid])].tolist()
    final = dict(zip(names, per_student("loss", valid).tolist(), strict=True))
    gain = per_student("initial", valid) - per_student("loss", valid)
    result = dict(students=student_count, scored_students=len(names), groups=groups,
                  scored_groups=int(valid.sum()), unscored=int((~valid).sum()),
                  observed=int(counts.sum()), missing_targets=int(r["missing"].sum()),
                  initial_gain=float(gain.mean()) if names else None, _student_losses=final,
                  reads=reads, available=available, seconds=seconds,
                  mean_reads=reads/groups, mean_available=available/groups,
                  mean_seconds=seconds/groups, read_fraction=reads/available if available else None,
                  auc=None, student_macro_auc=None, auc_students=0,
                  positives=0, negatives=0, ap=None, rmse=None, f1=None,
                  accuracy=None, ece=None, multi_target={})
    result.update({key: mean(key, valid) for key in _METRICS})
    for name, mask in (("all", multi), ("shared_direct_kc", multi & r["shared"].astype(bool))):
        result["multi_target"][name] = dict(groups=int(mask.sum()), students=len(np.unique(owner[mask])),
            **{key: mean(key, mask) for key in ("loss", "marginal_nll", "dependency_gain")})
    measured = all("interval" in b for b in batches)
    if not measured and any("interval" in b for b in batches):
        raise ValueError("incomplete count-interval measurements")
    result["correct_count_90"] = dict(
        groups=int(multi.sum()) if measured else 0,
        coverage=float(r["covered"][multi].mean()) if measured and multi.any() else None,
        mean_width=float(r["width"][multi].mean()) if measured and multi.any() else None)
    if not names:
        return result
    p, y = r["p"], r["y"]
    by_student = np.repeat(owner, counts)
    order = by_student.argsort(kind="stable")
    blocks = np.split(order, np.cumsum(np.unique(by_student, return_counts=True)[1])[:-1])
    aucs = [a for ids in blocks if (a := _ranking(p[ids], y[ids])[0]) is not None]
    auc, ap = _ranking(p, y)
    positive = int(y.sum())
    predicted = p >= .5
    denominator = positive + int(predicted.sum())
    tp = int(y[predicted].sum())
    bins = np.minimum((p * _BINS).astype(np.int64), _BINS - 1)
    result.update(
        auc=auc, auc_students=len(aucs),
        student_macro_auc=math.fsum(aucs)/len(aucs) if aucs else None,
        positives=positive, negatives=len(y)-positive, ap=ap,
        rmse=math.sqrt(float(np.square(p-y).mean())),
        f1=2*tp/denominator if denominator else 0.,
        accuracy=float((predicted == y).mean()),
        ece=float(np.abs(np.bincount(bins, weights=p-y)).sum()/len(y)),
    )
    return result
