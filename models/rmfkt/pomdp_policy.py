"""Cost-aware hierarchical acquisition on a frozen, fully visible public menu."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .flat_policy import _legal_scores, choose


def _decisions(module, keys, static, context, dynamic, menu):
    """Reuse the rollout kernels and reduction order with already gathered keys."""
    for c, d, m in zip(context.unbind(1), dynamic.unbind(1), menu.unbind(1), strict=True):
        yield module(keys, None, static, c, d, m)


class EvidenceScorer(nn.Module):
    """Score all roots with one key bank and query-specific linear coefficients.

    Public embeddings are encoded once per rollout or PPO replay. Only the compact
    keys, never a copy of the query context, are indexed by the full menu.
    """

    def __init__(self, width, context_dim):
        super().__init__()
        self.rank = min(width, 16)
        self.key = nn.Linear(width, self.rank)
        self.query = nn.Sequential(nn.Linear(context_dim, width), nn.SiLU(),
                                   nn.Linear(width, self.rank + 4 + 4 + 1))

    def encode(self, public):
        return self.key(public)

    def prepare_keys(self, public, index):
        """Gather compact keys once; share the same tensor across all replay steps."""
        return self.encode(public)[index]

    def forward(self, keys, index, static, context, dynamic, menu):
        q, s, d, bias = self.query(context).split((self.rank, 4, 4, 1), dim=-1)
        rows = keys[index] if keys.ndim == 2 else keys
        semantic = torch.bmm(rows, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.rank)
        fixed = torch.bmm(static, s.unsqueeze(-1)).squeeze(-1)
        changed = torch.bmm(dynamic, d.unsqueeze(-1)).squeeze(-1)
        return (semantic + fixed + changed + bias).masked_fill(~menu, 0.)

    def trajectory_scores(self, keys, static, context, dynamic, menu, *, stepwise=False):
        """Score stored decisions with this reader's own key and query projections."""
        if stepwise:  # Match the score-aware actor exactly for the frozen KL reference.
            return torch.stack(tuple(_decisions(self, keys, static, context, dynamic, menu)), 1)
        q, s, d, bias = self.query(context).split((self.rank, 4, 4, 1), -1)
        semantic = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(self.rank)
        fixed = torch.bmm(s, static.transpose(1, 2))
        changed = torch.bmm(dynamic.flatten(0, 1), d.reshape(-1, 4, 1)).reshape_as(menu)
        return (semantic + fixed + changed + bias).masked_fill(~menu, 0.)


def score_summary(scores, static, dynamic, menu):
    """Twelve public gate/critic inputs. The reader only learns from read losses."""
    scores = scores.detach()
    count = menu.sum(-1, keepdim=True).to(scores)
    # _legal_scores gives empty menus a single zero sentinel. Remove its mass
    # after softmax so both the entropy and the weighted features are zero.
    legal = _legal_scores(scores, menu)
    peak = legal.amax(-1, keepdim=True)
    mean = scores.masked_fill(~menu, 0.).sum(-1, keepdim=True) / count.clamp_min(1)
    prob = legal.softmax(-1).masked_fill(~menu, 0.)
    entropy = torch.special.entr(prob).sum(-1, keepdim=True) / count.clamp_min(2).log()
    pool = prob.unsqueeze(1)
    return torch.cat((peak, mean, peak - mean, entropy, torch.bmm(pool, static).squeeze(1),
                      torch.bmm(pool, dynamic).squeeze(1)), -1)


class PomdpPolicy(nn.Module):
    """Bernoulli stopping gate, conditional record selector and independent critic."""

    def __init__(self, width, context_dim, *, score_aware_stop: bool = False):
        super().__init__()
        self.reader = EvidenceScorer(width, context_dim)
        self.score_aware_stop = score_aware_stop
        # Both heads observe the belief, legal-menu size and masked feature means.
        state_dim = context_dim + 9 + (12 if score_aware_stop else 0)
        self.stop = nn.Sequential(nn.Linear(state_dim, width), nn.SiLU(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(state_dim, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.constant_(self.stop[-1].bias, -2.)

    def encode(self, public):
        return self.reader.encode(public)

    def prepare_keys(self, public, index):
        return self.reader.prepare_keys(public, index)

    def actor_parameters(self):
        yield from self.reader.parameters()
        yield from self.stop.parameters()

    def forward(self, keys, index, static, context, dynamic, menu):
        scores = self.reader(keys, index, static, context, dynamic, menu)
        count = menu.sum(1, keepdim=True).to(context)
        pooling = (menu / count.clamp_min(1)).unsqueeze(1)
        state = torch.cat((context, count.log1p(), torch.bmm(pooling, static).squeeze(1),
                           torch.bmm(pooling, dynamic).squeeze(1)), -1)
        if self.score_aware_stop:
            state = torch.cat((state, score_summary(scores, static, dynamic, menu)), -1)
        return self.stop(state).squeeze(-1), scores, self.critic(state).squeeze(-1)

    @staticmethod
    def trajectory_state(static, context, dynamic, menu):
        count = menu.sum(-1, keepdim=True).to(context)
        pool = menu / count.clamp_min(1)
        changing = torch.bmm(pool.reshape(-1, 1, menu.size(-1)), dynamic.flatten(0, 1))
        changing = changing.reshape(*menu.shape[:2], dynamic.size(-1))
        return torch.cat((context, count.log1p(), torch.bmm(pool, static), changing), -1)

    def trajectory(self, keys, static, context, dynamic, menu):
        """Evaluate stored decisions with one shared bank of prepared public keys."""
        if self.score_aware_stop:
            # The heads depend on extrema and entropy of the actual read logits.
            steps = _decisions(self, keys, static, context, dynamic, menu)
            return tuple(torch.stack(rows, 1) for rows in zip(*steps))
        scores = self.reader.trajectory_scores(keys, static, context, dynamic, menu)
        state = self.trajectory_state(static, context, dynamic, menu)
        return self.stop(state).squeeze(-1), scores, self.critic(state).squeeze(-1)


def select(stop_logit, scores, menu, training):
    """Return -1 for STOP. Ties among reads follow the stable public key order."""
    stop = torch.rand_like(stop_logit) < stop_logit.sigmoid() if training else stop_logit >= 0
    slot = choose(scores, menu, training)
    return slot.masked_fill(stop | ~menu.any(-1), -1)


def evaluate_actions(stop_logit, scores, menu, slot):
    """Joint log probability and separate gate/conditional entropies for each decision."""
    count = menu.sum(-1)
    empty = count == 0
    log_stop = F.logsigmoid(stop_logit)
    log_continue = F.logsigmoid(-stop_logit)
    log_reads = _legal_scores(scores, menu).log_softmax(-1).masked_fill(~menu, 0.)
    picked = log_reads.gather(-1, slot.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    logp = torch.where(slot < 0, log_stop, log_continue + picked)
    h_stop = -(log_stop.exp() * log_stop + log_continue.exp() * log_continue)
    h_read = -(log_reads.exp() * log_reads).sum(-1) / count.clamp_min(2).to(scores).log()
    return logp.masked_fill(empty, 0.), h_stop.masked_fill(empty, 0.), h_read


def conditional_read_kl(scores, reference_scores, menu):
    """KL(current || fixed reference) on the legal conditional read distribution."""
    logp = _legal_scores(scores, menu).log_softmax(-1).masked_fill(~menu, 0.)
    logref = _legal_scores(reference_scores.detach(), menu).log_softmax(-1).masked_fill(~menu, 0.)
    probability = logp.exp().masked_fill(~menu, 0.)
    return (probability * (logp - logref)).sum(-1).clamp_min(0.)


@torch.no_grad()
def gae(rewards, values, active, lam=.95):
    """Finite episodes with gamma=1. Voluntary STOP is active, forced end is padding."""
    values = values.masked_fill(~active, 0.)
    rewards = rewards.to(values)
    future = torch.zeros_like(values[:, 0])
    carry = torch.zeros_like(future)
    advantages = torch.empty_like(values)
    for t in reversed(range(values.size(1))):
        delta = rewards[:, t] + future - values[:, t]
        carry = (delta + lam * carry).masked_fill(~active[:, t], 0.)
        advantages[:, t] = carry
        future = values[:, t]
    return advantages, advantages + values


def ppo_loss(logp, old_logp, values, adv, returns, active, h_stop, h_read, weights, *,
             clip=.2, beta_stop=.01, beta_read=.01, read_penalty=None):
    """Clip the joint action ratio. Sum live decisions before applying learner weights."""
    n = active.sum().clamp_min(1)
    a = adv.detach().masked_fill(~active, 0.)
    centered = (a - a.sum() / n).masked_fill(~active, 0.)
    standardized = centered / (centered.square().sum() / n).sqrt().clamp_min(1e-6)
    ratio = (logp - old_logp.detach()).masked_fill(~active, 0.).exp()
    surrogate = torch.minimum(ratio * standardized, ratio.clamp(1 - clip, 1 + clip) * standardized)
    critic = .5 * F.smooth_l1_loss(values, returns.detach(), reduction="none")
    loss = critic - surrogate - beta_stop * h_stop - beta_read * h_read
    if read_penalty is not None:
        loss = loss + read_penalty
    return (loss.masked_fill(~active, 0.).sum(1) * weights).sum()
