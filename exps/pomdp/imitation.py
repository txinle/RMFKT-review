"""Fit-only deterministic demonstrations and price-conditioned behavior cloning."""
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from models.rmfkt.flat_policy import _legal_scores
from models.rmfkt.pomdp_policy import evaluate_actions
from .episode import REWARD_SCALE, collect, prepare_window
from .planning import DEFAULT_TOP_M


class FitTeacher:
    """Keep public slot ordinals and gross gains in RAM, never private event payloads."""

    @torch.no_grad()
    def __init__(self, data, model, scorer, budget, *, kind="bald", top_m=DEFAULT_TOP_M):
        bald = kind == "bald"
        method = "bald_demonstration" if bald else "demonstration"
        size = sum(len(t["targets"]) for t in data.fit)
        self.slots = torch.full((size, budget), -1, dtype=torch.long)
        self.gross = torch.zeros((size, budget))
        self.present = torch.zeros(size, dtype=torch.bool)
        graph = model.public_graph()
        for b, _, _ in data.batches("fit", 1, training=True):
            prepared = prepare_window(model, scorer, b, graph, planning=bald)
            trace, _ = collect(model, scorer, b, None, budget, 0., method=method,
                               prepared=prepared, top_m=top_m)
            ids = b["query_id"].cpu()
            if ids.unique().numel() != len(ids) or self.present[ids].any():
                raise ValueError("duplicate fit demonstration")
            self.slots[ids] = trace["public_slots"].cpu()
            self.gross[ids] = trace["gross"].cpu()
            self.present[ids] = True
        expected = np.concatenate([(~np.isnan(t["labels"])).any(1) for t in data.fit])
        if not torch.equal(self.present, torch.from_numpy(expected)):
            raise ValueError("fit demonstration roster differs from scorable fit queries")

    def batch(self, b):
        ids = b["query_id"].cpu()
        if not self.present[ids].all():
            raise ValueError("unknown fit demonstration")
        return self.slots[ids].to(b["index"].device), self.gross[ids].to(b["index"].device)


def fixed_cloning_loss(reader, trace, weights):
    """Student-weighted conditional read CE along the full feasible teacher path."""
    menu, slot = trace["menus"], trace["slots"]
    keys = reader.prepare_keys(trace["public"], trace["index"])
    logits = reader.trajectory_scores(keys, trace["static"], trace["contexts"], trace["dynamics"], menu)
    safe = slot.clamp_min(0).unsqueeze(-1)
    live = trace["active"] & (slot >= 0) & menu.gather(-1, safe).squeeze(-1)
    logp = _legal_scores(logits, menu).log_softmax(-1).gather(-1, safe).squeeze(-1)
    return -(logp.masked_fill(~live, 0.).sum(1) * weights).sum()


class Imitation(torch.nn.ModuleDict):
    """Fixed-budget reader initialization."""

    def __init__(self, initial, prices, *, fixed=False):
        super().__init__()
        self.prices = tuple(prices)
        if fixed:
            self["imitation_fixed"] = deepcopy(initial.reader)

    def optimizer(self):
        # AdamW maintains independent moment estimates for every parameter.
        groups = []
        if "imitation_fixed" in self:
            groups.append(dict(params=self["imitation_fixed"].parameters()))
        return torch.optim.AdamW(groups, lr=.0003, weight_decay=0.)

    def train_window(self, model, scorer, b, prepared, weights, cfg, teacher, optimizer):
        slots, gross = teacher.batch(b)
        demo, _ = collect(model, scorer, b, None, cfg.budget, 0., method="demonstration",
                          demonstration=slots, prepared=prepared)
        losses = []
        for _ in range(cfg.mini_epochs):
            optimizer.zero_grad(set_to_none=True)
            norms = []
            for i, (name, policy) in enumerate(self.items()):
                if name == "imitation_fixed":
                    loss = fixed_cloning_loss(policy, demo, weights)
                    parameters = policy.parameters()
                loss.backward()
                losses.append(loss.detach())
                norms.append(torch.nn.utils.clip_grad_norm_(parameters, 1.))
            if not torch.isfinite(torch.stack(norms + losses[-len(self):])).all():
                raise FloatingPointError("non-finite fit imitation objective or gradient")
            optimizer.step()
        return torch.stack(losses).mean()
