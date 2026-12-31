"""Compile frozen student shards once, ahead of all optimization windows."""
from hashlib import blake2b
from itertools import groupby

import numpy as np
import torch

from .scan_schedule import windows


def _bits(x, n):
    if x < 0 or x.bit_length() > n:
        raise ValueError("invalid frozen bitmap")
    return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8, "little"), np.uint8),
                         bitorder="little", count=n).astype(bool)


def _pad(rows, fill, dtype, minimum=0):
    out = np.full((len(rows), max(minimum, max(map(len, rows)))), fill, dtype=dtype)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


def student_table(obj, links, width, sources, base_ratio=None):
    """One canonical write for each attempt view: lone root or joined pair.

    The joined write occurs at the answer. A cutoff that exposes only the
    earlier auxiliary instead uses its own original slot. Eligibility comes
    exclusively from the signed menu, including target-item exclusions.
    """
    events, groups, queries = obj["events"], obj["groups"], obj["queries"]
    n, k = len(events), links.shape[1]
    if not n or not queries or len(obj["metadata"]) != n:
        raise ValueError("empty or malformed frozen shard")
    base = _bits(obj["base_mask"], n)
    # Preserve the frozen partition unless a new acquisition protocol is
    # explicitly selected. Family membership is constant across all cutoffs.
    if base_ratio is not None:
        if isinstance(base_ratio, bool) or base_ratio not in (0., .1, 1.):
            raise ValueError("base_ratio must be 0, 0.1 or 1")
        if base_ratio == .1:
            # Keep one fifth (in expectation) of the original ~50% free families.
            for i in np.flatnonzero(base):
                key = f"rmfkt-10|{obj['student']}|{obj['metadata'][i]['family_id']}"
                base[i] = int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") % 5 == 0
        else:
            base.fill(base_ratio == 1.)
    group = np.array([e[0] for e in events], np.int64)
    clock = np.asarray([g[0] for g in groups], np.float64)
    if np.any(group[1:] < group[:-1]) or np.any(np.diff(clock) <= 0):
        raise ValueError("unordered student groups")
    released = np.array([e[3] for e in events])
    if not np.isfinite(released).all() or (released < clock[group]).any():
        raise ValueError("invalid release clock")
    keys = [e[1] for e in events]
    if len(set(keys)) != n:
        raise ValueError("duplicate public key")
    order = np.argsort(keys)
    mate = np.full(n, -1, np.int64)
    joined = np.full(n, -1, np.int64)
    features = np.zeros((n, width), dtype=np.float32)
    valid = np.ones(n, bool)
    outcome = np.full(n, -1, np.int64)
    source = np.empty(n, np.int64)
    shared_root = np.empty(n, bool)
    families, answers, aux, coverage = {}, [], [], []
    for i, (e, meta) in enumerate(zip(events, obj["metadata"], strict=True)):
        _, _, kind, _, item, y, values = e
        source[i] = sources.index(kind)
        shared_root[i] = meta.get("granularity", "shared" if item is None else "item") == "shared"
        if kind == "answer":
            if y not in (0, 1) or item is None:
                raise ValueError("invalid answer")
            outcome[i] = y
        elif values is not None:
            features[i] = values
            if kind == "confidence":
                valid[i] = not bool(values[1])
        else:
            valid[i] = False
        cov = tuple(meta["coverage"]) if item is None else (item,)
        if any(j < 0 or j >= len(links) for j in cov):
            raise ValueError("invalid graph index")
        coverage.append(cov)
        if item is None:
            continue
        j = families.setdefault(meta["family_id"], i)
        if i != j:
            if (mate[j] != -1 or base[i] != base[j] or events[j][4] != item or
                    (outcome[j] >= 0) == (outcome[i] >= 0)):
                raise ValueError("invalid attempt pairing")
            a, u = (i, j) if outcome[i] >= 0 else (j, i)
            if group[u] > group[a]:
                raise ValueError("auxiliary after response")
            mate[i], mate[j] = j, i
            joined[i] = joined[j] = n + len(answers)
            answers.append(a)
            aux.append(u)
    if not np.isfinite(features).all():
        raise ValueError("nonfinite evidence")
    left = np.r_[np.arange(n), np.asarray(answers, np.int64)]
    right = np.r_[np.full(n, -1), np.asarray(aux, np.int64)]
    default = np.r_[base & (mate < 0), base[answers]]
    cov = _pad(coverage, -1, np.int64, 1)
    # Only materialize edges that exist. KC 0 is reserved for the student.
    direct = np.zeros((n, k), np.float32)
    for col in cov.T:
        ok = col >= 0
        direct[ok] += links[col[ok]]
    direct /= direct.sum(1, keepdims=True).clip(min=1)
    vr, node = np.nonzero(np.column_stack((np.ones(n), direct))[left])
    weight = np.where(node == 0, 1., direct[left[vr], (node-1).clip(min=0)])
    stride = len(groups)+1
    code, row = np.unique(node * stride + group[left[vr]], return_inverse=True)
    row = row.reshape(-1)
    segment, gid = np.divmod(code, stride)
    gaps = np.array([g[2] or 0. for g in groups])
    day = np.r_[0., np.cumsum(gaps)]
    if not np.allclose(np.diff(clock), gaps[:-1], atol=1e-8, rtol=0):
        raise ValueError("frozen time gaps disagree")
    delta = np.r_[0., np.diff(day[gid])]
    delta[1:][segment[1:] != segment[:-1]] = 0
    degree = np.bincount(vr)
    col = np.arange(len(vr)) - np.repeat(degree.cumsum()-degree, degree)
    edge = np.full((len(left), degree.max()), -1, np.int64)
    link = np.zeros(edge.shape, np.float32)
    edge[vr, col], link[vr, col] = row, weight
    target = _pad([q[2] for q in queries], -1, np.int64)
    labels = _pad([q[3] for q in queries], np.nan, np.float32)
    if target.shape != labels.shape or np.any((target < -1) | (target >= len(links))):
        raise ValueError("invalid target shape")
    masks = np.stack([_bits(int(q[4], 16), n) for q in queries])
    cutoff_day = np.asarray([q[1] for q in queries], np.float64) - clock[0]
    if not np.isfinite(cutoff_day).all():
        raise ValueError("non-finite query cutoff")
    policy_links = direct[~base] if base_ratio is None else direct
    policy_nodes = np.flatnonzero(policy_links.sum(0) > 0) + 1
    last_groups = np.empty(len(queries), np.int64)
    ends, tails, nodes, edited, signs, shared = [], [], [], [], [], []
    for qi, (_, cutoff, items, y, _, overrides, _) in enumerate(queries):
        mask = masks[qi]
        if (len(y) != len(items) or any(v not in (0, 1, None) for v in y)
                or np.any(mask & (released >= cutoff))):
            raise ValueError("invalid labels or premature release")
        if np.isin(cov[mask], items).any():
            raise ValueError("same-item leak in frozen directory")
        history = np.flatnonzero(mask)
        last = group[history[-1]] if history.size else -1
        last_groups[qi] = last
        end_gap = overrides.get(str(last), gaps[last]) if last >= 0 else 0.
        if last >= 0 and abs(clock[last]+end_gap-cutoff) > 1e-8:
            raise ValueError("invalid frozen terminal gap")
        visible = mask & base
        actual = np.r_[visible & ((mate < 0) | ~visible[mate]), visible[answers] & visible[aux]]
        prior = default & (group[left] <= last)
        change = np.flatnonzero(actual != prior)
        edited.append(change)
        signs.append(np.where(actual[change], 1., -1.))
        q = links[items]
        ids = np.r_[0, np.flatnonzero(q.sum(0))+1]
        nodes.append(ids)
        shared.append(np.flatnonzero(((q > 0) & ~np.isnan(labels[qi, :len(items), None])).sum(0) > 1))
        pos = np.searchsorted(code, ids*stride+last, side="right")-1
        pos[segment[pos] != ids] = -1
        ends.append(pos)
        tails.append(np.where(pos < 0, 0., day[last]+end_gap-day[gid[pos]]))
    # The actor may need a KC which is absent from all targets. Reuse the
    # student prefix, with the same cutoff and query-private replacement rows.
    positions = np.searchsorted(code, policy_nodes*stride+last_groups[:,None], side="right")-1
    positions[segment[positions] != policy_nodes] = -1
    terminal = np.where(positions < 0, 0., cutoff_day[:,None] - day[gid[positions]])
    rank = np.empty_like(order)
    rank[order] = np.arange(n)
    mate_slot = np.where(mate < 0, -1, rank[mate])
    return dict(student=obj["student"], group=group, source=source, valid=valid, outcome=outcome,
                cold_start=base_ratio == 0., root_slot=rank,
                mate_slot=mate_slot, shared_root=shared_root, cutoff_day=cutoff_day,
                policy_nodes=policy_nodes, policy_end=positions, policy_tail=terminal.astype(np.float32),
                features=features, coverage=cov, mate=mate, joined=joined, left=left, right=right,
                default=default, edge=edge, link=link, segment=segment, delta=delta.astype(np.float32),
                order=order, event_day=day[group], base=base,
                visible=masks[:, order], targets=target, labels=labels,
                end=_pad(ends, -1, np.int64), tail=_pad(tails, 0., np.float32),
                nodes=_pad(nodes, -1, np.int64), edit=_pad(edited, -1, np.int64),
                sign=_pad(signs, 0., np.float32), shared=_pad(shared, -1, np.int64))


def preload(split, graph, spec, base_ratio=None):
    links = graph.links.numpy()
    students = []
    for file, rows in groupby(split.rows, key=lambda r: r.file):
        rows = list(rows)
        obj = split._load(file, rows[0].sha256)
        if (len(obj["queries"]) != len(rows) or
                any(r.student != obj["student"] or r.key != q[0] or
                    r.observed != len(q[3])-q[3].count(None)
                    for r, q in zip(rows, obj["queries"], strict=True))):
            raise ValueError("query roster mismatch")
        students.append(student_table(obj, links, spec["behavior_width"], spec["sources"], base_ratio))
    split._load.cache_clear()
    return students


def _cat(rows, fill=0):
    width = max(x.shape[-1] for x in rows)
    return np.concatenate([x if x.shape[-1] == width else np.pad(
        x, ((0, 0), (0, width-x.shape[-1])), constant_values=fill) for x in rows])


def pack(parts, device):
    """Collate whole student slices. No Python event, KC or time-step loop."""
    columns = {}
    def add(key, arr):
        columns.setdefault(key, []).append(arr)
    root = view = slot = seg = 0
    cold_start = True
    for table, ids in parts:
        cold_start &= table["cold_start"]
        order = table["order"]
        visible = table["visible"][ids]
        base = table["base"][order]
        add("seen", visible & base)
        menu = visible & ~base
        add("menu", menu)
        add("index", np.broadcast_to(order + root, visible.shape))
        # Compact only on host metadata. The value of a candidate never
        # determines a slot. The empty menu has a single masked dummy slot.
        slots = np.flatnonzero(menu.any(axis=0))
        if not slots.size:
            slots = np.array([0])
        add("candidate_index", np.broadcast_to(order[slots] + root, (len(ids), len(slots))))
        add("candidate_menu", menu[:, slots])
        add("policy_nodes", np.broadcast_to(table["policy_nodes"], (len(ids), len(table["policy_nodes"]))))
        for key in ("targets", "labels", "nodes", "sign", "tail", "shared", "cutoff_day", "policy_tail"):
            add(key, table[key][ids])
        for key, offset in (("end", slot), ("policy_end", slot), ("edit", view)):
            x = table[key][ids]
            add(key, np.where(x < 0, -1, x+offset))
        for key in ("source", "features", "outcome", "coverage", "valid", "default",
                    "link", "delta", "event_day", "shared_root", "mate_slot", "root_slot"):
            add(key, table[key])
        for key, offset in (("left", root), ("right", root), ("mate", root),
                            ("joined", view), ("edge", slot)):
            x = table[key]
            add(key, np.where(x < 0, -1, x+offset))
        add("segment", table["segment"]+seg)
        add("local", table["segment"] != 0)
        add("node_id", table["segment"])
        add("single", np.arange(len(order))+view)
        root += len(order)
        view += len(table["left"])
        slot += len(table["delta"])
        seg += int(table["segment"][-1])+1
    out = {}
    for key, values in columns.items():
        fill = -1 if key in ("coverage", "edge", "end", "nodes", "targets", "shared", "edit",
                             "policy_end", "policy_nodes") else 0
        if key == "labels":
            fill = np.nan
        arr = _cat(values, fill) if values[0].ndim == 2 else np.concatenate(values)
        if key in ("nodes", "targets", "shared", "edit"):
            arr = arr[:, :int((arr >= 0).sum(1).max())]
        out[key] = torch.from_numpy(arr)
    for key, ref in (("tail","nodes"), ("end","nodes"), ("labels","targets"), ("sign","edit")):
        out[key] = out[key][:, :out[ref].shape[1]]
    if cold_start:
        # A structural flag avoids reading a device scalar to choose the KV layout.
        out["cold_start"] = torch.empty(0, dtype=torch.bool)
    if torch.device(device).type == "cuda":
        return {k: v.pin_memory().to(device, non_blocking=True) for k,v in out.items()}
    return out
