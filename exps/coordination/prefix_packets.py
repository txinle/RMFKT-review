"""Read the student-prefix storage of rmfkt-query-1. No raw data or feature engineering."""
from dataclasses import dataclass
from functools import lru_cache
import gzip
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import re
from stat import S_IFMT, S_IFREG
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from models.rmfkt.contracts import DirectoryPrefix, Event, Evidence, Graph, Group, Query
from .packets import _content, digest


class _DevelopmentArchive:
    """Index only the exact development shards. Payloads remain compressed until selected."""

    def __init__(self, path, queries):
        if not path.is_file() or path.is_symlink() or path.resolve().parent != path.parent:
            raise ValueError('Invalid query archive path')
        members = {}
        for role in ('fit', 'validation'):
            for i, shard in enumerate(queries[role]):
                relative = f'{role}/{i:05d}.json.gz'
                if shard['file'] != relative:
                    raise ValueError('Noncanonical development shard path')
                members[relative] = relative.replace('/', '-')
        self.members = members
        self.zip = ZipFile(path, 'r')
        entries = self.zip.infolist()
        if (len(entries) != len(members) or {e.filename for e in entries} != set(members.values())
                or any(e.orig_filename != e.filename or e.compress_type != ZIP_STORED
                       or e.flag_bits & 1 or S_IFMT(e.external_attr >> 16) not in (0, S_IFREG)
                       for e in entries)):
            self.zip.close()
            raise ValueError('Unexpected, missing or duplicate development archive member')

    def read(self, relative, checksum):
        if relative not in self.members:
            raise ValueError('Outside development archive')
        data = self.zip.read(self.members[relative])
        if digest(data) != checksum:
            raise ValueError('frozen file digest mismatch')
        return data


@dataclass(frozen=True, slots=True)
class Row:
    student: str
    key: str
    observed: int
    file: str
    sha256: str
    number: int


def _rows(index, roster):
    rows, people = [], set()
    for shard in index:
        sid = shard['student']
        if sid in people or not all(re.fullmatch('[a-f0-9]{64}', shard[k])
                                    for k in ('shared_sha256', 'sha256')):
            raise ValueError('Invalid or duplicate student shard')
        people.add(sid)
        keys = set()
        for j, (key, n) in enumerate(shard['plan']):
            if not isinstance(key, str) or not key or key in keys or type(n) is not int or n < 0:
                raise ValueError('Invalid query plan')
            keys.add(key)
            rows.append(Row(sid, key, n, shard['file'], shard['sha256'], j))
        if not any(n for _, n in shard['plan']):
            raise ValueError('Unscorable student')
    if people != set(roster):
        raise ValueError('Query roster mismatch')
    return tuple(rows)


def _match(left, right, roster):
    def pairs(index):
        return {s['student']: (s['plan'], s['shared_sha256']) for s in index}
    _rows(right, roster)
    if pairs(left) != pairs(right):
        raise ValueError('Paired students, labels, history, clocks or target positions differ')


def _positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def decode(obj, row, graph, device):
    key, cutoff, targets, y, menu, gaps, _ = obj['queries'][row.number]
    if (obj['student'] != row.student or key != row.key or len(y) != len(targets)
            or any(v not in (0, 1, None) for v in y) or len(y) - y.count(None) != row.observed):
        raise ValueError('Query does not match its frozen index')
    labels = torch.tensor([float('nan') if v is None else v for v in y], device=device, dtype=torch.float32)
    mask = int(menu, 16)
    if mask < 0 or mask.bit_length() > len(obj['events']):
        raise ValueError('Invalid menu bitmap')
    selected = [(i, obj['events'][i]) for i in _positions(mask)]
    directory = tuple(e[1] for _, e in selected)
    store, history = {}, []
    previous = 0
    for group_id, members in groupby(selected, key=lambda pair: pair[1][0]):
        at, native, default = obj['groups'][group_id]
        # Project the two frozen masks onto the same directory. No timestamps are inferred.
        prefix_mask = int(native, 16) & mask
        if prefix_mask < 0 or prefix_mask & ~previous:
            raise ValueError('Invalid native history bitmap')
        contiguous = prefix_mask == (previous & ((1 << prefix_mask.bit_length()) - 1))
        prefix = (DirectoryPrefix(directory, prefix_mask.bit_count()) if contiguous else
                  frozenset(obj['events'][j][1] for j in _positions(prefix_mask)))
        events = []
        for i, (_, name, source, released, item, answer, values) in members:
            previous |= 1 << i
            extra = obj["metadata"][i] if "metadata" in obj else {}
            events.append(Event(name, source, released, item, **extra))
            store[name] = Evidence(answer, None if values is None else torch.tensor(
                values, dtype=torch.float32, device=device))
        history.append(Group(at, gaps.get(str(group_id), default), tuple(events), prefix))
    base = frozenset(obj["events"][i][1] for i in _positions(mask & obj.get("base_mask", 0)))
    return Query(row.student, key, cutoff, graph, tuple(targets), tuple(history), base), store, labels


class PrefixSplit:
    def __init__(self, root, rows, graph, dataset, archive=None, extension=None):
        self.root, self.rows, self.graph, self.dataset = root, rows, graph, dataset
        self.archive = archive
        self.extension = extension
        self._group_counts = {}
        self._load = lru_cache(maxsize=4)(self._load)

    def _load(self, file, sha):
        body = self.archive.read(file, sha) if self.archive is not None else _content(self.root, file, sha)
        obj = json.loads(gzip.decompress(body))
        return self.extension.apply(obj, file, sha) if self.extension else obj

    def _get(self, idx):
        if type(idx) is not int or not 0 <= idx < len(self.rows):
            raise IndexError('Query outside frozen split')
        row = self.rows[idx]
        return row, self._load(row.file, row.sha256)

    def history_size(self, idx):
        row, obj = self._get(idx)
        return int(obj["queries"][row.number][4], 16).bit_count()

    def time_groups(self, idx):
        """Count occupied groups in the frozen directory, independent of labels and policy."""
        if type(idx) is not int or not 0 <= idx < len(self.rows):
            raise IndexError("Query outside frozen split")
        row = self.rows[idx]
        key = (row.file, row.sha256)
        if key not in self._group_counts:
            obj = self._load(*key)
            ids = np.fromiter((event[0] for event in obj["events"]), dtype=np.int64)
            starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
            counts = []
            for query in obj["queries"]:
                mask = int(query[4], 16)
                if mask < 0 or mask.bit_length() > len(ids):
                    raise ValueError("Invalid frozen menu bitmap")
                if not mask:
                    counts.append(0)
                    continue
                raw = mask.to_bytes((len(ids)+7)//8, "little")
                bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
                counts.append(int(np.maximum.reduceat(bits[:len(ids)], starts).sum()))
            self._group_counts[key] = tuple(counts)
        return self._group_counts[key][row.number]

    def read(self, idx, device):
        row, obj = self._get(idx)
        if self.extension is None:
            graph = self.graph(str(device))
        elif self.extension.asof is not None:
            graph = self.extension.snapshot(self.graph, row, obj["queries"][row.number][1], str(device))
        else:
            graph = self.extension.graph(self.graph, row.file, str(device))
        return decode(obj, row, graph, device)

    def scorer_confidence(self, idx):
        if self.dataset != 'eedi':
            raise ValueError('No self-reports in this package')
        row, obj = self._get(idx)
        return list(obj['queries'][row.number][6])


class PrefixStorage:
    def __init__(self, package, manifest, peer, extension=None):
        self.package = package
        self.graph_sha = manifest['graph_sha256']
        self.graph = lru_cache(maxsize=2)(self._graph)
        if manifest.get('historical_profiles') is not False or manifest['time_unit'] != 'day':
            raise ValueError('Unexpected profile or time contract')
        package.indices = {role: _rows(index, package.roster[role])
                           for role, index in manifest['queries'].items()}
        if package.scope == 'main':
            if peer is None:
                raise ValueError('Paired EdNet requires a peer')
            raw = (Path(peer) / 'manifest.json').read_bytes()
            other = json.loads(raw)
            if ({other['dataset'], package.dataset} != {'ednet-kt3', 'ednet-kt4'}
                    or set(other['queries']) != {'fit', 'validation'}
                    or any(manifest[k] != other[k] for k in ('collection', 'format', 'scope', 'storage',
                           'model', 'roster', 'graph_sha256', 'behavior_fields', 'compiler_sha256',
                           'source_sha256', 'time_unit', 'same_item', 'historical_profiles'))):
                raise ValueError('Different paired package identities')
            for role in package.indices:
                _match(manifest['queries'][role], other['queries'][role], package.roster[role])
            package.identity['peer'] = digest(raw)
            package.peer = other['sealed_index_sha256']
        elif peer is not None:
            raise ValueError('Peer supplied for unpaired data')
        for sha in [package.test_digest, self.graph_sha] + ([package.peer] if package.scope == 'main' else []):
            if not isinstance(sha, str) or not re.fullmatch('[a-f0-9]{64}', sha):
                raise ValueError('Invalid package hash')
        path = package.root / 'queries.zip'
        self.archive = (_DevelopmentArchive(path, manifest['queries'])
                        if path.exists() or path.is_symlink() else None)
        self.extension = None
        if extension is not None:
            from .interface import Interface
            self.extension = Interface(package, manifest, extension)

    def _graph(self, device):
        raw = _content(self.package.root, 'graph.pt', self.graph_sha)
        return Graph(**torch.load(BytesIO(raw), weights_only=True, map_location=device))

    def development(self, role):
        p = self.package
        return PrefixSplit(p.root, p.indices[role], self.graph, p.dataset, self.archive, self.extension)

    def sealed(self, root, peer, extension=None):
        if (self.extension is None) != (extension is None):
            raise ValueError("development and sealed packages must use matching interfaces")
        p = self.package
        directory = Path(root).resolve()
        index = json.loads(_content(directory, 'index.json', p.test_digest))
        if p.scope == 'main':
            if peer is None:
                raise ValueError('Missing paired test index')
            other = json.loads(_content(Path(peer).resolve(), 'index.json', p.peer))
            _match(index, other, p.roster['test'])
        elif peer is not None:
            raise ValueError('Unexpected paired test index')
        side = self.extension.test_view(p, index, extension) if self.extension else None
        return PrefixSplit(directory, _rows(index, p.roster['test']), self.graph, p.dataset, extension=side)
