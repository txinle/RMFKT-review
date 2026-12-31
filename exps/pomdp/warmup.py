"""Non-adaptive public warm-up."""

import torch

from models.rmfkt.flat_policy import choose


def _overlap(b, links):
    """Share at least one direct KC; skip the first (student) graph edge."""
    targets = b["targets"]
    target_kc = ((links[targets.clamp_min(0)] > 0) & (targets >= 0)[..., None]).any(1)
    edge = b["edge"][b["single"], 1:][b["candidate_index"]]
    ids = (b["node_id"][edge.clamp_min(0)] - 1).clamp_min(0)
    shared = target_kc.gather(1, ids.flatten(1)).reshape_as(ids)
    return (shared & (edge >= 0)).any(-1)


@torch.no_grad()
def prefix_actions(b, budget, mode, links, *, return_slots=False):
    """Return global roots or compact candidate slots, with -1 for padding.

    Mixed chooses one selector per query (35% uniform, 25% KC-recency, 15%
    source-balanced, 25% single-source priority split equally between sources).
    The prefix length is uniform, including zero and full length.
    All modes except mixed spend the full feasible budget.
    """
    if mode not in ("uniform", "recency", "source", "mixed") or budget < 0:
        raise ValueError("invalid prefix mode or budget")
    menu, index = b["candidate_menu"], b["candidate_index"]
    cap = menu.sum(1).clamp_max(budget)
    if mode == "mixed":
        draw = torch.rand(len(menu), device=menu.device)
        length = (torch.rand_like(draw) * (cap + 1)).long()
        by_time = (draw >= .35) & (draw < .60)
        by_source = (draw >= .60) & (draw < .75)
        dominant = draw >= .75
        prefer_first = draw < .875
    else:
        length = cap
    if mode in ("mixed", "recency"):
        overlap = _overlap(b, links)
        day = b["event_day"][index]
    if mode in ("mixed", "source"):
        source = b["source"][index]
        # All four packages expose two source types: answer and its auxiliary.
        first = source == 0
        if mode == "mixed":
            preferred = dominant[:, None] & (first == prefer_first[:, None])

    actions = []
    for step in range(budget):
        if mode != "recency":
            logits = torch.zeros_like(menu, dtype=torch.float32)
            if mode in ("mixed", "source"):
                n = (menu & first).sum(1, keepdim=True)
                counts = torch.where(first, n, menu.sum(1, keepdim=True) - n)
                balanced = -counts.clamp_min(1).float().log()
                logits = balanced if mode == "source" else torch.where(by_source[:, None], balanced, logits)
            eligible = menu
            if mode == "mixed":
                priority = menu & preferred
                eligible = torch.where(priority.any(1, keepdim=True), priority, menu)
            slot = choose(logits, eligible, True)
        if mode in ("mixed", "recency"):
            same = menu & overlap
            eligible = torch.where(same.any(1, keepdim=True), same, menu)
            recent = choose(day, eligible, False)
            slot = recent if mode == "recency" else torch.where(by_time, recent, slot)
        action = slot if return_slots else index.gather(1, slot[:, None]).squeeze(1)
        actions.append(action.masked_fill(step >= length, -1))
        menu = menu.scatter(1, slot[:, None], False)
    return actions
