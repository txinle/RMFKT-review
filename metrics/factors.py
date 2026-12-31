"""Conditional Gaussian-factor quadrature for RMFKT."""
import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def _sobol(dimensions, seed):
    """Build randomized standard normal coordinates once before training."""
    with torch.device("cpu"):
        engine = torch.quasirandom.SobolEngine(dimensions, scramble=True, seed=seed)
        u = engine.draw(64, dtype=torch.float64)
        return torch.special.ndtri(u.clamp(2. ** -31, 1. - 2. ** -31))


class _LogHermite(torch.autograd.Function):
    """Log E sigmoid(location + scale * Z) and its two first derivatives.

    Store only sufficient derivatives, not a target x draw x GH-node tensor
    for every prefix in the backward graph.
    """

    @staticmethod
    def forward(ctx, location, scale, nodes, log_weights):
        x = location.unsqueeze(-1) + scale.unsqueeze(-1) * nodes
        terms = F.logsigmoid(x) + log_weights
        value = terms.logsumexp(-1)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            slope = (terms - value.unsqueeze(-1)).exp() * torch.sigmoid(-x)
            ctx.save_for_backward(slope.sum(-1), (slope * nodes).sum(-1))
            ctx.scale_shape = scale.shape
        return value

    @staticmethod
    def backward(ctx, grad):
        loc_grad, scale_grad = ctx.saved_tensors
        return grad * loc_grad, (grad * scale_grad).sum_to_size(ctx.scale_shape), None, None


class FactorScorer(torch.nn.Module):
    """Batched Gaussian-logit scoring with a compact shared-factor axis.

    The loader packs KC columns shared by two or more scored targets into
    shared_idx[B,S], padded with -1. The remaining independent innovations
    collapse into a single normal per target. All rules are created on CPU at
    startup, then moved with this module. Labels are used only for the NLL.
    """

    def __init__(self, max_shared: int, *, seed: int = 0):
        super().__init__()
        if type(max_shared) is not int or max_shared < 0:
            raise ValueError("invalid shared KC count")
        nodes, weights = np.polynomial.hermite_e.hermegauss(64)
        self.register_buffer("nodes", torch.from_numpy(nodes))
        self.register_buffer("log_weights", torch.from_numpy(np.log(weights / math.sqrt(2*math.pi))))
        if max_shared:
            noise = torch.cat([_sobol(max_shared + 1, seed + i) for i in range(4)])
            self.register_buffer("noise", noise)
            self.register_buffer("repeated_nodes", self.nodes.repeat(4))
            self.register_buffer("repeated_weights", self.log_weights.repeat(4) - math.log(4))

    def _log_gh(self, location, scale):
        return _LogHermite.apply(location, scale, self.nodes, self.log_weights)

    @staticmethod
    def _std(common, local):
        return torch.linalg.vector_norm(torch.cat((common[..., None], local), dim=-1), dim=-1)

    def marginals(self, center: Tensor, common: Tensor, local: Tensor) -> Tensor:
        """All reports and actor disagreement use the same univariate rule."""
        std = self._std(common.double(), local.double())
        return self._probability(center, self._log_gh(center.double(), std))

    @staticmethod
    def _probability(center, log_p):
        p = log_p.exp().clamp_max(1.).to(center)
        # Symmetry puts zero exactly on the positive decision threshold.
        # Preserve the true quadrature derivative at that point.
        return p + torch.where(center == 0, .5-p, 0.).detach()

    def marginal_nll(self, center, common, local, labels):
        """Use the same GH rule in log space, including saturated predictions."""
        observed = ~labels.isnan()
        signs = labels.double().masked_fill(~observed, 0.) * 2 - 1
        std = self._std(common.double(), local.double())
        logs = self._log_gh(signs * center.double(), std)
        return -logs.masked_fill(~observed, 0.).sum(-1) / observed.sum(-1).clamp_min(1)

    def forward(self, center: Tensor, common: Tensor, local: Tensor, labels: Tensor,
                shared_idx: Tensor, *, return_marginal_loss=False):
        """Return per-scored-item joint NLL [B] and marginal P(correct) [B,T].

        All-missing rows use a zero-gradient placeholder. They only contribute
        to query and acquisition counts, never the denominator of a metric.
        """
        mu, u, kc = center.double(), common.double(), local.double()
        observed = ~labels.isnan()
        counts = observed.sum(-1)
        signs = labels.double().masked_fill(~observed, 0.) * 2 - 1
        std = self._std(u, kc)
        log_p = self._log_gh(mu, std)
        marginals = self._probability(center, log_p)
        # Re-integrate the negative sign rather than subtracting p from one
        # when a wrong target has an extremely large positive logit.
        single = torch.where(signs > 0, log_p, self._log_gh(-mu, std))
        single = single.masked_fill(~observed, 0.).sum(-1)
        marginal_loss = -single / counts.clamp_min(1)
        output = (marginals, marginal_loss) if return_marginal_loss else (marginals,)
        if center.size(1) == 1:
            return (marginal_loss.to(center), *output)

        locations, scale, outer_weights = self._conditional(mu, u, kc, shared_idx)
        conditional = self._integrate(signs[..., None] * locations, scale)
        joint = (conditional.masked_fill(~observed[..., None], 0.).sum(1)
                 + outer_weights).logsumexp(-1)
        log_prob = torch.where(counts <= 1, single, joint)
        return ((-log_prob / counts.clamp_min(1)).to(center), *output)

    def _conditional(self, mu, u, kc, shared_idx):
        s = shared_idx.size(1)
        if s:
            # Append one zero sentinel. Padded slots must not remove KC zero.
            ids = shared_idx.masked_fill(shared_idx < 0, kc.size(-1))
            padded = F.pad(kc, (0, 1))
            common_kc = padded.gather(-1, ids[:, None].expand(-1, kc.size(1), -1))
            private = padded.scatter(-1, ids[:, None].expand(-1, kc.size(1), -1), 0.)
            # Mixed buckets can contain both genuinely shared rows and rows
            # where only U is common. Use the Hermite rule for the latter.
            use_sobol = (shared_idx >= 0).sum(-1, keepdim=True) > 0
            shocks = torch.where(use_sobol, self.noise[:, 0], self.repeated_nodes)
            outer_weights = torch.where(use_sobol, -math.log(self.noise.size(0)),
                                        self.repeated_weights)
            shift = common_kc @ self.noise[:, 1:s+1].T + u[..., None] * shocks[:, None]
        else:
            private = kc
            outer_weights = self.log_weights
            shift = u[..., None] * self.nodes
        scale = torch.linalg.vector_norm(private, dim=-1, keepdim=True)
        return mu[..., None] + shift, scale, outer_weights

    def _integrate(self, locations, scale):
        # Bound temporary integration memory independently of batch/target size.
        chunk = max(1, 32768 // (locations.size(0) * locations.size(1)))
        return torch.cat([self._log_gh(x, scale) for x in locations.split(chunk, -1)], dim=-1)

    @torch.no_grad()
    def count_interval(self, center, common, local, labels, shared_idx):
        """Central 90% count interval from a mixture of conditional count PMFs."""
        location, scale, weights = self._conditional(center.double(), common.double(),
                                                      local.double(), shared_idx)
        probs = self._integrate(location, scale).exp().masked_fill(labels.isnan()[..., None], 0.)
        pmf = torch.ones_like(probs[:, :1])
        for p in probs.split(1, dim=1):
            pmf = F.pad(pmf * (1-p), (0, 0, 0, 1)) + F.pad(pmf * p, (0, 0, 1, 0))
        cdf = (pmf * weights.exp().reshape(-1, 1, probs.size(-1))).sum(-1).cumsum(-1)
        return torch.stack(((cdf < .05).sum(-1), (cdf < .95).sum(-1)), -1)
