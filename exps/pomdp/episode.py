"""Freeze inference for collection. PPO replays only the public, detached policy inputs."""
import torch
from torch.nn import functional as F

from models.rmfkt.flat_policy import choose, _legal_scores
from models.rmfkt.pomdp_policy import conditional_read_kl, evaluate_actions, gae, ppo_loss, select
from .warmup import prefix_actions
from .data import query_rows
from .planning import DEFAULT_TOP_M, lookahead_scores

EXTRA = 14
REWARD_SCALE = 100.

@torch.no_grad()
def prepare_window(model, scorer, b, graph=None, *, planning=False):
    options = {"planning": True} if planning else {}
    bank = model.prepare(b, **options) if graph is None else model.prepare(b, graph=graph, **options)
    # With no base observations the student and KC contents are zero. The bias-free
    # injection is zero as well, so the K=0 prediction is the public forecast.
    global_p = None if bank["empty_base"] else scorer.marginals(*model.global_forecast(b, bank))
    return bank, global_p


class PaidRows:
    """Copy one routing vector per decision, overlapping count and menu updates."""

    def __init__(self, index):
        self.host = torch.empty(len(index), dtype=torch.bool, pin_memory=index.is_cuda)
        self.device = index.device
        self.ready = torch.cuda.Event() if index.is_cuda else None

    def submit(self, paid):
        self.host.copy_(paid, non_blocking=self.ready is not None)
        if self.ready is not None:
            self.ready.record(torch.cuda.current_stream(self.device))

    def indices(self):
        if self.ready is not None:
            self.ready.synchronize()
        rows = self.host.nonzero().flatten()
        if len(rows) == len(self.host):
            return None
        return rows.to(self.device, non_blocking=True)


def _step(model, scorer, b, bank, actions, global_p, need_belief, *, decision_only=False):
    history, policy_history = model.rollout_history(b, bank, actions) if need_belief else (None, None)
    pred, states = model.predict(b, bank, actions, return_states=True, history_state=history)
    if decision_only:
        p = scorer.marginals(*pred[:3])
        values = dict(p=p)
    else:
        loss, p, marginal = scorer(*pred[:3], b["labels"], b["shared"], return_marginal_loss=True)
        values = dict(loss=loss, p=p, marginal_nll=marginal)
    obs = model.belief(b, bank, actions, pred, p, p if global_p is None else global_p, states=states,
                       policy_history=policy_history) if need_belief else None
    return values, obs


def _context(belief, previous, last, remaining, cost):
    u = belief["uncertainty"]
    price = u.new_full((len(u), 1), cost * REWARD_SCALE)
    return torch.cat((belief["target"], u, u[:, :1]-previous[:, :1],
                      u[:, 2:3]-previous[:, 2:3], price, torch.full_like(price, remaining), last), 1)


def _observed(model, b, bank, belief, root):
    safe = root.clamp_min(0)
    y = b["outcome"][safe]
    return torch.stack((b["source"][safe].float(), (y >= 0).float(), y.clamp_min(0).float(),
                        b["valid"][safe].float(), model.surprise(b, bank, belief, root)), 1
                       ).masked_fill((root < 0)[:, None], 0.)


@torch.no_grad()
def collect(model, scorer, b, policy, budget, cost, *, method="ppo", training=False,
            snapshots=False, diagnostics=False, threshold=0., prepared=None, compact=True,
            top_m=DEFAULT_TOP_M, demonstration=None):
    """One complete on-policy batch, or a reader path with prefix reports."""
    bald_demo = method == "bald_demonstration"
    planner = bald_demo
    if model.training or budget < 1 or method not in (
            "ppo", "uniform", "recency", "demonstration", "bald_demonstration", "imitation_fixed"):
        raise ValueError("collection requires an eval-mode predictor and a positive budget")
    demo = bald_demo or method == "demonstration"
    if demo and (snapshots or diagnostics or sum((bald_demo, policy is not None, demonstration is not None)) != 1):
        raise ValueError("demonstrations require one teacher or cached fit slots, and no metrics")
    if prepared is None:
        prepared = prepare_window(model, scorer, b, planning=planner)
    bank, global_p = prepared
    index, menu = b["candidate_index"], b["candidate_menu"]
    available = menu.sum(1)
    fixed = method in ("uniform", "recency")
    plan = prefix_actions(b, budget, method, model.links) if fixed else None
    keys = policy.prepare_keys(bank["public"], index) if policy is not None else None
    counts = index.new_zeros((len(menu), model.sources.num_embeddings))
    voluntary = torch.zeros_like(available, dtype=torch.bool)
    last = bank["public"].new_zeros((len(menu), 5))
    variance = switch = tv = last.new_full((len(menu),), torch.nan)
    trace = dict(public=bank["public"], index=index)
    actions, states, reports, losses, teacher_gains = [], [], [], [], []
    route = PaidRows(index) if compact else None
    # The cloned actor consumes only decision-time beliefs. Neither target labels,
    # joint quadrature nor a prediction after the final paid decision is needed.
    step_options = {"decision_only": True} if demo else {}
    for t in range(budget if demo else budget + 1):
        need_belief = t == 1 or (t < budget and (not fixed or t == 0))
        rows = route.indices() if t and route is not None else None
        if t == 0 and "initial_step" in bank and not demo:
            values, obs = bank["initial_step"]
        elif rows is None:
            values, obs = _step(model, scorer, b, bank, actions, global_p, need_belief, **step_options)
        elif len(rows):
            sub = query_rows(b, rows)
            view = dict(bank, public_menu=tuple(x.index_select(0, rows) for x in bank["public_menu"]))
            update, belief = _step(model, scorer, sub, view, [a[rows] for a in actions],
                                   global_p[rows], need_belief, **step_options)
            values = {k: v.index_copy(0, rows, update[k]) for k, v in values.items()}
            if need_belief:
                obs = {k: v if k == "static" else v.index_copy(0, rows, belief[k])
                       for k, v in obs.items()}
        p = values["p"]
        if t == 0 and global_p is None:
            global_p = p
        if not demo:
            loss = values["loss"]
            losses.append(loss)
        if need_belief:
            if t == 0:
                first = obs
                trace["static"] = obs["static"]
                previous = obs["uncertainty"]
            if t == 1:
                variance = obs["uncertainty"][:, 2].expm1()
            # The supervised estimator predicts gross gain. Price enters only the net-gain test.
            context = _context(obs, previous, last, (budget-t)/budget, cost if method == "ppo" else 0.)
            previous = obs["uncertainty"]
        if snapshots or t == budget:
            reads = counts.sum(1)
            out = dict(labels=b["labels"], target_mask=b["targets"] >= 0, p=p,
                       initial=losses[0], loss=loss, reads=reads, cost=reads.float(),
                       available=available, shared=(b["shared"] >= 0).sum(1) > 0,
                       marginal_nll=values["marginal_nll"],
                       voluntary=voluntary, source_reads=counts,
                       entropy0=first["uncertainty"][:, 0], variance1=variance,
                       switch=switch, tv=tv)
            if snapshots:
                reports.append(out)
        if t == budget:
            break
        active = menu.any(1)
        if fixed:
            root = plan[t]
        else:
            dynamic = obs["dynamic"]
            if method == "ppo":
                stop, scores, value = policy(keys, index, trace["static"], context, dynamic, menu)
                slot = select(stop, scores, menu, training)
                logp, _, _ = evaluate_actions(stop, scores, menu, slot)
            elif planner:
                score = lookahead_scores(model, scorer, b, bank, actions, obs, p, menu, top_m,
                                         exhaust_zero=False)
                slot = choose(score, menu, False)
                gross = score.gather(1, slot[:, None]).squeeze(1).clamp_min(0.).masked_fill(~active, 0.)
                teacher_gains.append(gross)
            elif demo and demonstration is not None:
                public_slot = demonstration[:, t]
                root = b["index"].gather(1, public_slot.clamp_min(0)[:, None])
                eligible = (index == root) & menu & (public_slot >= 0)[:, None]
                slot = eligible.long().argmax(1).masked_fill(~eligible.any(1), -1)
            elif method == "imitation_fixed":
                logits = policy(keys, index, trace["static"], context, dynamic, menu)
                slot = choose(logits, menu, False)
            slot = slot.masked_fill(~active, -1)
            if method in ("ppo", "demonstration"):
                state = dict(slots=slot, contexts=context, dynamics=dynamic, menus=menu, active=active)
                if method == "ppo":
                    state.update(old_logp=logp, values=value)
                states.append(state)
            root = index.gather(1, slot.clamp_min(0)[:, None]).squeeze(1).masked_fill(slot < 0, -1)
            if not bald_demo and (not demo or t + 1 < budget):
                last = _observed(model, b, bank, obs, root)
        actions.append(root)
        if demo and t + 1 == budget:
            break
        voluntary = voluntary | (active & (root < 0))
        paid = root >= 0
        if route is not None:
            route.submit(paid)
        counts = counts.scatter_add(1, b["source"][root.clamp_min(0), None], paid.long()[:, None])
        menu = menu & paid[:, None] & (index != root[:, None])
    if states:
        trace.update({key: torch.stack([s[key] for s in states], 1) for key in states[0]})
    if demo:
        if teacher_gains:
            roots = torch.stack(actions, 1)
            trace["public_slots"] = b["root_slot"][roots.clamp_min(0)].masked_fill(roots < 0, -1)
            trace["gross"] = torch.stack(teacher_gains, 1)
        return trace, {}
    if states:
        loss = torch.stack(losses, 1)
        paid = trace["slots"] >= 0
        trace["gains"] = (loss[:, :-1] - loss[:, 1:]).masked_fill(~paid, 0.)
        trace["rewards"] = trace["gains"] - cost * paid.float()
        if method == "ppo":
            trace["adv"], trace["returns"] = gae(
                REWARD_SCALE * trace["rewards"], trace["values"], trace["active"])
    if snapshots:
        trace["snapshots"] = reports
    if planner:
        roots = torch.stack(actions, 1)
        trace["public_slots"] = b["root_slot"][roots.clamp_min(0)].masked_fill(roots < 0, -1)
        trace["gross"] = torch.stack(teacher_gains, 1)
    return trace, out


def replay(policy, trace, weights, beta, *, ref_reader=None, kl_coef=0., critic_only=False,
           kl_totals=None):
    """One PPO mini-epoch. A detached trajectory never holds an inference graph."""
    index = trace["index"]
    menu = trace["menus"]
    active = trace["active"]
    inputs = (trace["static"], trace["contexts"], trace["dynamics"], menu)
    if critic_only and not policy.score_aware_stop:
        values = policy.critic(policy.trajectory_state(*inputs)).squeeze(-1)
    else:
        keys = policy.prepare_keys(trace["public"], index)
        stop, score, values = policy.trajectory(keys, *inputs)
    if critic_only:
        errors = .5 * F.smooth_l1_loss(values, trace["returns"].detach(), reduction="none")
        critic_loss = (errors.masked_fill(~active, 0.).sum(1) * weights).sum()
        if ref_reader is None or kl_totals is None:
            return critic_loss
        if not policy.score_aware_stop:
            with torch.no_grad():
                keys = policy.prepare_keys(trace["public"], index)
                score = policy.reader.trajectory_scores(keys, *inputs)
    read_penalty = None
    if ref_reader is not None and (kl_coef > 0 or kl_totals is not None):
        with torch.no_grad():
            ref_keys = ref_reader.prepare_keys(trace["public"], index)
            ref_scores = ref_reader.trajectory_scores(ref_keys, *inputs, stepwise=policy.score_aware_stop)
        kl = conditional_read_kl(score, ref_scores, menu)
        if kl_totals is not None:
            kl_totals[0].add_(kl.detach().masked_fill(~active, 0.).sum(dtype=kl_totals.dtype))
            kl_totals[1].add_(active.sum())
        if kl_coef > 0 and not critic_only:
            read_penalty = kl_coef * kl
    if critic_only:
        return critic_loss
    logp, hs, hr = evaluate_actions(stop, score, menu, trace["slots"])
    return ppo_loss(logp, trace["old_logp"], values, trace["adv"], trace["returns"],
                    active, hs, hr, weights, beta_stop=beta,
                    beta_read=beta, read_penalty=read_penalty)
