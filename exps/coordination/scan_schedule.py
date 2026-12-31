"""Plan multi-student optimizer windows from frozen query counts on the host."""

from heapq import heapify, heappop, heappush
from math import ceil
from random import Random


def _slots(sizes, work, order, n_windows, diversity):
    """Apportion distinct (student, window) slots, at least one per student."""
    limit = {s: min(n_windows, sizes[s]) for s in order}
    target = min(diversity * n_windows, sum(limit.values()))
    parts = dict.fromkeys(order, 1)
    heap = [(-work[s], i, s) for i, s in enumerate(order) if limit[s] > 1]
    heapify(heap)
    for _ in range(target - len(order)):
        _, i, s = heappop(heap)
        parts[s] += 1
        if parts[s] < limit[s]:
            heappush(heap, (-work[s] / parts[s], i, s))
    return parts


def _cap_episodes(bins, episode_batch):
    """Move excess quotas, always retaining one episode per reserved slot."""
    spare = []
    excess = []
    for i, batch in enumerate(bins):
        used = sum(map(len, batch.values()))
        if used < episode_batch:
            heappush(spare, (used, i))
        elif used > episode_batch:
            excess.append((used - episode_batch, batch))
    for amount, batch in excess:
        while amount:
            used, i = heappop(spare)
            s = max(batch, key=lambda k: len(batch[k]))
            moved = min(amount, len(batch[s]) - 1, episode_batch - used)
            bins[i].setdefault(s, []).extend(batch[s][-moved:])
            del batch[s][-moved:]
            amount -= moved
            if used + moved < episode_batch:
                heappush(spare, (used + moved, i))


def windows(sizes, episode_batch, students_per_batch, seed, *, counts=None, response_batch=None):
    """Return an epoch of complete query slices without a single-student tail.

    The episode cap is strict. The response count is a balancing target:
    splitting a multi-item query here would duplicate a policy decision.
    A student can occupy at most one slot per window, even with a long history.
    """
    if min(episode_batch, students_per_batch) < 1 or (response_batch is not None and response_batch < 1):
        raise ValueError("Batch sizes must be positive")
    if any(n < 0 for n in sizes):
        raise ValueError("Negative query count")
    if counts is not None and (len(counts) != len(sizes) or any(
            len(row) != n or any(c <= 0 for c in row) for row, n in zip(counts, sizes))):
        raise ValueError("Expected one positive answer count per scored query")
    total = sum(sizes)
    if not total:
        return []
    rng = Random(seed)
    order = [s for s, n in enumerate(sizes) if n]
    rng.shuffle(order)
    n_windows = ceil(total / episode_batch)
    responses = counts is not None and response_batch is not None
    if responses:
        # A group larger than the target still occupies only one window.
        mass = {s: sum(min(c, response_batch) for c in counts[s]) for s in order}
        n_windows = max(n_windows, ceil(sum(mass.values()) / response_batch))
        work = {s: max(mass[s] / response_batch, sizes[s] / episode_batch) for s in order}
    else:
        work = {s: sizes[s] / episode_batch for s in order}
    parts = _slots(sizes, work, order, n_windows, students_per_batch)

    # Assign distinct slots first, breaking ties by the burden already placed.
    # Taking a student's slots together keeps the window diversities within one.
    bins = [{} for _ in range(n_windows)]
    heap = [(0, 0., i) for i in range(n_windows)]
    for s in sorted(order, key=work.get, reverse=True):
        chunks = []
        for j in range(parts[s]):
            lo, hi = j * sizes[s] // parts[s], (j + 1) * sizes[s] // parts[s]
            load = (hi - lo) / episode_batch
            if responses:
                load = max(load, sum(counts[s][lo:hi]) / response_batch)
            chunks.append((load, lo, hi))
        pending = []
        for load, lo, hi in sorted(chunks, reverse=True):
            slots, used, i = heappop(heap)
            bins[i][s] = list(range(lo, hi))
            pending.append((slots + 1, used + load, i))
        for entry in pending:
            heappush(heap, entry)
    _cap_episodes(bins, episode_batch)
    result = [[(s, sorted(rows)) for s, rows in batch.items()] for batch in bins]
    rng.shuffle(result)
    return result
