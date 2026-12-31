"""Student/KC affine histories and query-private replacement of frozen time groups."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Prefix(NamedTuple):
    a: Tensor
    b: Tensor
    log_product: Tensor
    before: Tensor
    after: Tensor


def _interleave(first: Tensor, rest: Tensor, odd: Tensor) -> Tensor:
    even = torch.cat((first, rest))
    pairs = odd.shape[0]
    interleaved = torch.stack((even[:pairs], odd), dim=1).flatten(0, 1)
    return torch.cat((interleaved, even[pairs:]))


def _scan(a: Tensor, b: Tensor, log_a: Tensor, segment: Tensor) -> tuple[Tensor, Tensor]:
    """Scan state and log products in O(rows) work and log2(rows) depth."""
    if b.shape[0] < 2:
        return b, log_a
    right = a[1::2]
    # A new segment has a zero carry for the state. Log products instead
    # restart at log(a), never log(0) or the difference of global totals.
    same = segment[1::2] == segment[:-1:2]
    odd, odd_log = _scan(right * a[:-1:2], b[1::2] + right[:, None] * b[:-1:2],
                         log_a[1::2] + same * log_a[:-1:2], segment[1::2])
    n = (b.shape[0] - 1) // 2
    rest = b[2::2] + a[2::2, None] * odd[:n]
    rest_log = log_a[2::2] + (segment[2::2] == segment[1:-1:2]) * odd_log[:n]
    return _interleave(b[:1], rest, odd), _interleave(log_a[:1], rest_log, odd_log)


def prefix_scan(a: Tensor, b: Tensor, segment: Tensor) -> Prefix:
    """Scan sorted (student, node, group) rows, resetting at each segment.

    Each segment starts with zero state. Include empty timed slots for nodes
    that may receive paid evidence later. Double accumulation protects the
    cancellation of independently excluded terms in a shared prefix.
    """
    if a.ndim == 2:
        # Both scales write the same statistics. Never merge their carry factors.
        channels = [prefix_scan(factor, b, segment) for factor in a.unbind(-1)]
        return Prefix(a, b, torch.stack([c.log_product for c in channels], 1),
                      torch.stack([c.before for c in channels], 1),
                      torch.stack([c.after for c in channels], 1))
    start = torch.cat((torch.ones_like(segment[:1], dtype=torch.bool),
                       segment[1:] != segment[:-1]))
    factor = a.double()
    after, log_product = _scan(factor.masked_fill(start, 0), b.double(), factor.log(), segment)
    before = torch.cat((torch.zeros_like(after[:1]), after[:-1])).masked_fill(start[:, None], 0)
    return Prefix(a, b, log_product, before, after)


def corrected(prefix: Prefix, end: Tensor, edits: Tensor, new_a: Tensor, new_b: Tensor,
              *, empty_base=False) -> Tensor:
    """Read inclusive endpoints, replacing any number of groups in parallel.

    end [...], edits [..., M] use absolute scan indices (-1 for no state or
    padding). Active edits must be unique, chronological, in the endpoint's
    segment and at or before the endpoint. The caller coalesces same-group
    disclosures before passing their complete replacement transitions.

    At an edit g inject (a'_g-a_g) S_{g-1} + b'_g-b_g using the *base*
    predecessor. Propagate this difference through all later *edited* gates.
    The strict suffix sum accounts for interactions among edits in O(M) work
    independent of the underlying history length.
    """
    if prefix.a.ndim == 2:
        outputs = []
        for k in range(prefix.a.size(1)):
            channel = Prefix(prefix.a[:, k], prefix.b, prefix.log_product[:, k],
                             prefix.before[:, k], prefix.after[:, k])
            outputs.append(corrected(channel, end, edits, new_a[..., k], new_b,
                                     empty_base=empty_base))
        return torch.stack(outputs, -2)
    if prefix.a.shape[0] == 0:
        return prefix.b.new_zeros((*end.shape, prefix.b.shape[-1]))
    idx = end.clamp_min(0)
    if edits.shape[-1] == 0:
        return prefix.after[idx].masked_fill((end < 0).unsqueeze(-1), 0).to(prefix.b.dtype)
    g = edits.clamp_min(0)
    active = (edits >= 0) & (end.unsqueeze(-1) >= edits)
    old = prefix.a[g].double()
    replace = torch.where(active, new_a.double(), old)
    log_change = replace.log() - old.log()
    suffix = log_change.flip(-1).cumsum(-1).flip(-1) - log_change
    log_tail = prefix.log_product[idx].unsqueeze(-1) - prefix.log_product[g] + suffix
    tail = log_tail.masked_fill(~active, -torch.inf).exp()
    if empty_base:
        # All base writes, predecessor states and terminal states are exactly zero.
        return (tail.unsqueeze(-1) * new_b.double()).sum(-2).to(prefix.b.dtype)
    state = prefix.after[idx].masked_fill((end < 0).unsqueeze(-1), 0)
    change = ((replace - old).unsqueeze(-1) * prefix.before[g]
              + (new_b.double() - prefix.b[g].double()))
    return (state + (tail.unsqueeze(-1) * change).sum(dim=-2)).to(prefix.b.dtype)


class AffineState(nn.Module):
    """Learned erase/write transitions with discounted response moments."""

    def __init__(self, width: int, tied_decay: bool = False, epsilon: float = 1e-6, *,
                 dual_timescale: bool = False):
        super().__init__()
        if width < 1 or not 0 < epsilon < 1:
            raise ValueError("Expected positive width and 0 < epsilon < 1")
        self.epsilon = epsilon
        if dual_timescale and tied_decay:
            raise ValueError("dual timescales require independent student and KC decays")
        self.dual_timescale = dual_timescale
        if dual_timescale:
            self.log_tau = nn.Parameter(torch.tensor([0., math.log(30.)]).repeat(2, 1))
            self.mix_logits = nn.Parameter(torch.zeros(2, 2))
        else:
            self.log_tau = nn.Parameter(torch.zeros(1 if tied_decay else 2))
        self.erase = nn.Linear(width + 4, 2)
        nn.init.constant_(self.erase.bias, -3.0)
        self.readout = nn.Linear(width + 3, 3)
        self.conflict_gain = nn.Parameter(torch.zeros(()))

    @staticmethod
    def statistics(message: Tensor, weight: Tensor, correct: Tensor,
                   observed: Tensor, public_probability: Tensor | None = None) -> Tensor:
        """Return W, observed mass, first/second residual moments, content.

        Only disclosed labels contribute to response statistics. An optional
        baseline must be a public item prior, independent of recurrent state.
        """
        residual = correct if public_probability is None else correct - public_probability
        residual = torch.where(observed, residual, 0).to(message.dtype)
        weight = weight.to(message.dtype)
        mass = weight * observed
        moments = torch.stack((weight, mass, mass * residual, mass * residual.square()), -1)
        return torch.cat((moments, weight.unsqueeze(-1) * message), -1)

    def transition(self, stats: Tensor, delta_days: Tensor, is_local: Tensor) -> tuple[Tensor, Tensor]:
        """Build one transition per whole time group, including empty slots."""
        local = is_local.long()
        mass = stats[..., 0]
        gate = self.erase(stats / (1 + mass.unsqueeze(-1)))
        gamma = gate.gather(-1, local.unsqueeze(-1)).squeeze(-1).sigmoid()
        keep = 1 - torch.where(mass > 0, gamma, 0)
        if self.dual_timescale:
            tau = self.log_tau.exp()[local]
            a = torch.exp(-delta_days.to(stats.dtype).unsqueeze(-1) / tau) * keep.unsqueeze(-1)
            return a.clamp(self.epsilon, 1), stats
        tau = self.log_tau.exp().expand(2)[local]
        a = torch.exp(-delta_days.to(stats.dtype) / tau) * keep
        return a.clamp(self.epsilon, 1), stats

    def empty_decay(self, delta_days, local):
        """Zero write mass makes the learned erase term exactly one."""
        if self.dual_timescale:
            tau = self.log_tau.exp()[local.long()]
            return (-delta_days.to(tau).unsqueeze(-1) / tau).exp().clamp(self.epsilon, 1.)
        tau = self.log_tau.exp().expand(2)[local.long()]
        return (-delta_days.to(tau) / tau).exp().clamp(self.epsilon, 1.)

    def read(self, state: Tensor, is_local: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Read content, mean, conditional variance and common-factor loading."""
        state = state.to(self.readout.weight.dtype)
        if self.dual_timescale and is_local is None:
            raise ValueError("node-specific readout requires the student/KC indicator")
        weight, mass, first, second = state[..., :4].unbind(-1)
        h = state[..., 4:] / (1 + weight.unsqueeze(-1))
        # Shrink the response summary by its observed mass, analogously to h.
        # This keeps a numerically cancelled or very old observation from
        # producing a full-strength residual by division through tiny mass.
        residual = first / (1 + mass)
        conflict = ((second - first.square() / mass.clamp_min(self.epsilon))
                    / (1 + mass)).clamp_min(0)
        features = torch.stack((weight.log1p(), mass.log1p(), residual), -1)
        mean, scale, loading = self.readout(torch.cat((h, features), -1)).unbind(-1)
        variance = F.softplus(scale) + F.softplus(self.conflict_gain) * conflict + self.epsilon
        if self.dual_timescale:
            slow = self.mix_logits.softmax(-1)[:, 1][is_local.long()]
            # Interpolate the two readouts only after their nonlinear shrinkage.
            h = torch.lerp(h[..., 0, :], h[..., 1, :], slow[..., None])
            mean, variance, loading = (torch.lerp(x[..., 0], x[..., 1], slow)
                                       for x in (mean, variance, loading))
        return h, mean, variance, loading
