"""Compile development sidecars from numeric shards. The CLI never opens sealed records."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re

import numpy as np

from exps.coordination.interface import PARTITION, TRANSFORM, VERSION
from exps.coordination.packets import Package, _content, digest

DATASETS = ("eda", "eedi", "ednet_kt3", "ednet_kt4")


def _family(dataset, key, kind):
    if dataset == "eda":
        if kind in ("answer", "behavior") and key.startswith(kind + "/"):
            return key.split("/", 1)[1]
    elif dataset == "eedi":
        suffix = ":confidence" if kind == "confidence" else ""
        if kind in ("answer", "confidence") and re.fullmatch(r"eedi:\d+" + suffix, key):
            return key.removesuffix(suffix)
    elif dataset in ("ednet-kt3", "ednet-kt4"):
        if (kind == "answer" and re.fullmatch(r"r\d+q\d+", key)
                or kind == "behavior" and re.fullmatch(r"r\d+", key)):
            return key
    raise ValueError("unrecognized public event identity")


def partition(obj, dataset):
    """Freeze family assignment before intersecting with the original legal masks."""
    student = obj["student"]
    queries = {q[0]: q[2] for q in obj["queries"]}
    first, anchors, channels, units = {}, {}, defaultdict(set), []
    ednet = dataset.startswith("ednet-")
    for group, key, kind, release, item, y, values in obj["events"]:
        family = _family(dataset, key, kind)
        if (not family or anchors.setdefault(family, item) != item or kind in channels[family]
                or not math.isfinite(release) or not 0 <= group < len(obj["groups"])
                or not obj["groups"][group][0] <= release
                or (item is None) != (ednet and kind == "behavior")
                or (y not in (0, 1) if kind == "answer" else y is not None)
                or ((values is not None) != (ednet or kind != "answer"))
                or ednet and len(values) != 17):
            raise ValueError("inconsistent event family, clock or payload")
        channels[family].add(kind)
        first[family] = min(first.get(family, release), release)
        # Shared bundle keys exactly equal the original query key. For other media the
        # frozen exclusion bitmap is authoritative. No tag is inferred from private data.
        coverage = queries.get(key, []) if item is None else [item]
        units.append([family, coverage, ednet and kind == "answer"])
    if dataset == "eedi" and any(v != {"answer", "confidence"} for v in channels.values()):
        raise ValueError("incomplete answer and self-report pair")
    base = set()
    for shared in (False, True):
        order = sorted((time, k) for k, time in first.items() if (anchors[k] is None) == shared)
        for j, (_, k) in enumerate(order):
            if j % 2 == 0:
                token = f"rmfkt-coverage-v1|{student}|{k}".encode()
                selected = sha256(token).digest()[0] < 128
            else:
                selected = not selected
            if selected:
                base.add(k)
    widths = [1 + int(u[2]) for u in units]
    new_base = sum(1 << j for j, key in enumerate(
        k for k, _, split in units for _ in range(1 + int(split))) if key in base)
    # Expand both group and query bitmaps in exactly the same coordinates.
    original = np.repeat(np.arange(len(units)), np.asarray(widths, dtype=np.intp))
    byte_count = (len(units) + 7) // 8
    def expand(mask):
        bits = int(mask, 16)
        if bits < 0 or bits.bit_length() > len(units):
            raise ValueError("invalid source bitmap")
        if not ednet:
            return mask
        raw = np.frombuffer(bits.to_bytes(byte_count, "little"), dtype=np.uint8)
        projected = np.unpackbits(raw, bitorder="little")[original]
        out = np.packbits(projected, bitorder="little").tobytes()
        return format(int.from_bytes(out, "little"), "x")
    return dict(student=student, units=units, base=format(new_base, "x"),
                native=[expand(g[1]) for g in obj["groups"]], menus=[expand(q[4]) for q in obj["queries"]])


def _ratio(n, d):
    return np.divide(n, d, out=np.zeros_like(n, dtype=np.float64), where=d > 0)


def population(links, rows):
    """Last row contains all fit students. Row j excludes fit student j everywhere.

    Average repeated answers within student and item, then items within student,
    then supported students equally. Shared direct KC edges define a union, never
    a count of paths. Attempts are reported separately from distinct students.
    """
    size, kc_count = links.shape
    people = len(rows)
    counts = np.zeros((size, people + 1), dtype=np.int32)
    correct = np.zeros_like(counts)
    for j, records in enumerate(rows):
        for i, y in records:
            if not 0 <= i < size:
                raise ValueError("answer anchor outside graph")
            counts[i, j] += 1
            correct[i, j] += y
    means = _ratio(correct, counts)
    observed = counts > 0
    unique = observed.sum(axis=1) == 1
    def omit(x):
        return x.sum() - x
    def describe(rate, attempts):
        n = omit((attempts > 0).astype(np.int32))
        return np.stack((_ratio(omit(rate), n), n, omit(attempts)), axis=1)
    def group(ids):
        attempts = counts[ids].sum(axis=0)
        n = observed[ids].sum(axis=0)
        return describe(_ratio(means[ids].sum(axis=0), n), attempts)
    baseline = group(slice(None)).astype(np.float32)
    item = np.zeros((people + 1, size, 8), dtype=np.float32)
    kc = np.zeros((people + 1, kc_count, 3), dtype=np.float32)
    active = observed.any(axis=1)
    by_kc = []
    for k in range(kc_count):
        ids = np.flatnonzero(active & (links[:, k] > 0))
        by_kc.append(set(ids))
        kc[:, k] = group(ids)
    for i in range(size):
        item[:, i, :3] = describe(means[i], counts[i])
        ids = sorted(set().union(*(by_kc[k] for k in np.flatnonzero(links[i]))) - {i})
        if not ids:
            continue
        peers = group(ids)
        item[:, i, 3:5] = peers[:, :2]
        item[:, i, 5] = len(ids) - observed[ids][unique[ids]].sum(axis=0)
        item[:, i, 6] = omit((observed[i] & observed[ids].any(axis=0)).astype(np.int32))
        item[:, i, 7] = peers[:, 2]
    return item, kc, baseline


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def _put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return digest(data)


def compile_dataset(root, output, *, peer=None, root_sha256=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("choose a new sidecar directory outside the frozen package")
    p = Package(root, peer=peer)
    m = json.loads((root / "manifest.json").read_bytes())
    if not p.storage or not p.storage.archive or m["same_item"] != "exclude_all_target_items":
        raise ValueError("requires a frozen archive with whole-target exclusion")
    graph = p.storage.graph("cpu")
    roles, rows, totals = {}, [], Counter()
    for role in ("fit", "validation"):
        roles[role] = []
        split = p.development(role)
        for s in m["queries"][role]:
            obj = split._load(s["file"], s["sha256"])
            if (obj["student"] != s["student"] or
                    [[q[0], len(q[3]) - q[3].count(None)] for q in obj["queries"]] != s["plan"]):
                raise ValueError("student or query plan mismatch")
            side = partition(obj, p.dataset)
            bits, j, contributions = int(side["base"], 16), 0, []
            for event, (_, _, split_event) in zip(obj["events"], side["units"], strict=True):
                if event[2] == "answer" and bits >> j & 1:
                    contributions.append((event[4], event[5]))
                j += 1 + int(split_event)
            if role == "fit":
                rows.append(contributions)
            totals.update(students=1, queries=len(obj["queries"]), units=j, base_units=bits.bit_count(),
                          source_events=len(obj["events"]), labels=sum(q[1] for q in s["plan"]))
            buf = BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=3, mtime=0) as stream:
                stream.write(_encode(side))
            body = buf.getvalue()
            sha = _put(output / s["file"], body)
            roles[role].append(dict(student=s["student"], file=s["file"], sha256=sha,
                                    source_sha256=s["sha256"]))
    arrays = population(graph.links.numpy(), rows)
    statistics = []
    for i in [*range(len(rows)), -1]:
        buf = BytesIO()
        np.savez_compressed(buf, item_stats=arrays[0][i], kc_stats=arrays[1][i], population_stats=arrays[2][i])
        statistics.append(_put(output / f"stats/{i}.npz", buf.getvalue()))
    manifest = dict(version=VERSION, partition=PARTITION, transform=TRANSFORM, dataset=p.dataset,
                    source=p.identity, root_sha256=root_sha256, roles=roles, statistics=statistics,
                    totals=dict(totals), sealed=False)
    _put(output / "manifest.json", _encode(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.data.resolve()):
        parser.error("output must be outside the original data tree")
    raw = (args.data / "manifest.json").read_bytes()
    parent = json.loads(raw)
    if parent["collection"] != "rmfkt":
        parser.error("unexpected dataset collection")
    selected = set(args.dataset or DATASETS)
    if selected.intersection(DATASETS[2:]):
        selected.update(DATASETS[2:])
    for name in sorted(selected):
        for file in ("graph.pt", "manifest.json", "queries.zip"):
            with (args.data / name / file).open("rb") as f:
                checksum = sha256()
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    checksum.update(chunk)
                if checksum.hexdigest() != parent["datasets"][name]["files"][file]:
                    raise ValueError("root inventory mismatch")
    paired = None
    for name in sorted(selected):
        peer = {"ednet_kt3": "ednet_kt4", "ednet_kt4": "ednet_kt3"}.get(name)
        spec = compile_dataset(args.data / name, args.output / name,
                               peer=args.data / peer if peer else None, root_sha256=digest(raw))
        if peer:
            current = ([s["sha256"] for rows in spec["roles"].values() for s in rows], spec["statistics"])
            if paired is not None and current != paired:
                raise ValueError("paired unit directories, partitions or population differ")
            paired = current
        print(name, spec["totals"], flush=True)


if __name__ == "__main__":
    main()
