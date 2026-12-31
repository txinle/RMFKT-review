"""One-read mutual information between a binary disclosure and each target."""
import torch
from torch.nn import functional as F

from .data import query_rows

DEFAULT_TOP_M = 8


def _entropy(p):
    return -(torch.xlogy(p, p) + torch.xlogy(1-p, 1-p))


def _binary_information(conditional, probability, targets):
    # The two conditional predictions can be very close. Accumulate the entropy
    # difference in double precision before casting back to the model dtype.
    p0, p1 = conditional.double().unbind(1)
    weight = probability.double()[:, None]
    mixture = torch.lerp(p0, p1, weight)
    information = (_entropy(mixture) - torch.lerp(_entropy(p0), _entropy(p1), weight)).clamp_min(0.)
    valid = targets >= 0
    return (information.masked_fill(~valid, 0.).sum(1) / valid.sum(1).clamp_min(1)).to(conditional)


def _answer_order(b, belief, menu):
    index = b["candidate_index"]
    binary = menu & (b["source"][index] == 0)
    # Stable sorts give KC overlap priority, then the most recent public
    # event time, then the original public key order within a student's menu.
    newest = b["event_day"][index].masked_fill(~binary, -torch.inf).argsort(
        dim=1, descending=True, stable=True)
    priority = binary.long() + (binary & (belief["static"][..., 0] > 0)).long()
    order = priority.gather(1, newest).argsort(dim=1, descending=True, stable=True)
    return binary, newest.gather(1, order)


def _counterfactuals(model, scorer, b, bank, actions, roots, rows):
    """Evaluate both disclosures without consulting any candidate's actual payload."""
    # Only a base-visible or previously paid auxiliary mate may contribute to
    # the joined answer write. Missing or unread mates use the null token.
    mate = b["mate"][roots]
    known = (mate >= 0) & b["seen"][rows, b["mate_slot"][roots].clamp_min(0)]
    for read in actions:
        known = known | ((mate >= 0) & (read[rows] == mate))
    auxiliary = bank["paid_tokens"][(mate+1).masked_fill(~known, 0)]
    anchor, _, _ = model._anchor(bank["items"], b["coverage"][roots])
    token = (bank["public"][roots, None] + model.relation(anchor).unflatten(-1, (2, -1))).flatten(0, 1)
    message = model.message(torch.cat((token, auxiliary.repeat_interleave(2, 0)), -1))
    mass = model.write(message).sigmoid().squeeze(-1)
    roots = roots.repeat_interleave(2)
    y = torch.arange(2, device=roots.device).repeat(len(rows))
    stats = model.state.statistics(message, mass, y, torch.ones_like(y, dtype=torch.bool),
                                   bank["prior_logits"][roots].sigmoid())
    null = len(bank["stats"])
    simulated = dict(bank, null_stat=null,
                     stats=torch.cat((bank["stats"], torch.zeros_like(stats[:1]), stats)))
    offset = torch.arange(len(y), device=y.device)
    key = None
    if model.loops and model.m3_cross:
        mean, scale, value = model.kv(token).chunk(3, -1)
        key = len(bank["root_kv"]) + offset
        simulated["root_kv"] = torch.cat((bank["root_kv"], torch.cat((mean, F.softplus(scale), value), -1)))
    simulated["hypothesis"] = (roots, null + 1 + offset, key)
    rows = rows.repeat_interleave(2)
    # Counterfactual predict has no outcome, feature, target-label or scoring-mask inputs.
    fields = ("targets", "nodes", "end", "tail", "edit", "sign", "index", "seen", "menu",
              "cutoff_day", "root_slot", "mate", "joined", "single", "left", "edge", "link",
              "node_id", "delta", "local", "event_day", "valid", "cold_start")
    sub = query_rows({k: b[k] for k in fields if k in b}, rows)
    pred = model.predict(sub, simulated, [a[rows] for a in actions] + [roots])
    return scorer.marginals(*pred[:3]).unflatten(0, (-1, 2))


@torch.no_grad()
def lookahead_scores(model, scorer, b, bank, actions, belief, p, menu, top_m, *, exhaust_zero=False):
    """Rank shortlisted answers by mutual information; auxiliary fallback ranks last."""
    if type(top_m) is not int or top_m < 1:
        raise ValueError("lookahead requires a positive public shortlist size")
    roots = b["candidate_index"]
    # Auxiliary operation counts, confidence/missingness and EdNet behavior
    # vectors lack a frozen generative law. Fixed-budget acquisition ranks them
    # below even a zero-information answer. Their economic gross gain is zero.
    scores = torch.full_like(menu, -torch.inf, dtype=p.dtype)
    scores.masked_fill_(menu & (b["source"][roots] != 0), -1.)
    binary, order = _answer_order(b, belief, menu)
    limit = menu.size(1) if exhaust_zero else min(top_m, menu.size(1))
    for start in range(0, limit, top_m):
        slots = order[:, start:start+top_m]
        eligible = binary.gather(1, slots)
        if start:
            # At zero price a shortlist can certify a profitable read, but cannot
            # certify stopping until all remaining legal answers have zero gain.
            eligible = eligible & (scores.amax(1, keepdim=True) <= 0)
        rows, cols = eligible.nonzero(as_tuple=True)
        if not len(rows):
            break
        for query, slot in zip(rows.split(128), slots[rows, cols].split(128)):
            root = roots[query, slot]
            mu = belief["mu"][query]
            probability = (bank["prior_logits"][root] + mu[:, 0]
                           + (bank["links"][root] * mu[:, 1:]).sum(-1)).sigmoid()
            conditional = _counterfactuals(model, scorer, b, bank, actions, root, query)
            scores[query, slot] = _binary_information(conditional, probability, b["targets"][query])
    return scores
