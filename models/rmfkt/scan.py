"""RMFKT. One differentiable event bank per multi-student optimizer window."""

import torch
from torch import nn
from torch.nn import functional as F

from .affine import AffineState, Prefix, corrected, prefix_scan


class ScanModel(nn.Module):
    def __init__(self, graph, feature_width, sources, width=64, loops=3, *,
                 heads=4, dropout=.1, item_dropout=.2, tied_decay=False, gate_only=False,
                 rasch_items=False, m3_cross=True, m3_kernel="w2",
                 dual_timescale: bool = False):
        super().__init__()
        if type(heads) is not int or heads <= 0 or width <= 0 or width % heads:
            raise ValueError("width must be a positive multiple of heads")
        if type(m3_cross) is not bool or m3_kernel not in ("w2", "dot"):
            raise ValueError("invalid M3 cross-attention switch or kernel")
        self.m3_cross, self.m3_kernel = m3_cross, m3_kernel
        self.heads = heads
        self.loops, self.gate_only = loops, gate_only
        self.register_buffer("links", graph.links.float(), persistent=False)
        self.register_buffer("neighbors", graph.neighbors.float(), persistent=False)
        self.items = nn.Embedding(len(graph.links), width)
        self.kcs = nn.Embedding(graph.links.shape[1], width)
        nn.init.normal_(self.items.weight, std=.05)
        nn.init.normal_(self.kcs.weight, std=.1)
        self.item_dropout = item_dropout
        self.semantic = nn.ModuleDict()
        for name in ("item_text", "item_image", "item_kc_text", "kc_text"):
            x = getattr(graph, name)
            if x is not None:
                self.register_buffer(name, x.float(), persistent=False)
                self.semantic[name] = nn.Linear(x.shape[1], width, bias=False)
        self.sources = nn.Embedding(sources, width)
        self.feature = nn.Linear(feature_width, width, bias=False)
        self.relation = nn.Linear(width, 2 * width)
        self.time = nn.Linear(1, width, bias=False)
        self.message = nn.Sequential(nn.Linear(width * 2, width), nn.Tanh())
        self.write = nn.Linear(width, 1)
        self.state = AffineState(width, tied_decay=tied_decay, dual_timescale=dual_timescale)
        self.inject = nn.Linear(2 * width, width, bias=False)
        self.inject_dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(width * 2, width)
        self.base_norm = nn.LayerNorm(width)
        self.base_ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(2*width, width))
        self.base_final = nn.LayerNorm(width)
        self.mean = nn.Linear(width, width)
        self.sigma = nn.Linear(width + 1, width)
        self.self_value = nn.Linear(width, width)
        self.self_out = nn.Linear(width, width)
        self.kv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.tau_self = nn.Parameter(torch.zeros(heads))
        self.tau_cross = nn.Parameter(torch.zeros(heads))
        self.w_kc = nn.Parameter(torch.zeros(heads))
        self.w_time = nn.Parameter(torch.zeros(heads))
        self.loop_norm = nn.LayerNorm(width)
        self.loop_ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(2*width, width))
        self.alpha_self = nn.Parameter(torch.full((width,), .01))
        self.alpha_cross = nn.Parameter(torch.full((width,), .01))
        self.alpha_ff = nn.Parameter(torch.full((width,), .01))
        self.prior_head = nn.Linear(width, 1)
        self.head = nn.Linear(width, 1)
        self.rasch_items = rasch_items
        if rasch_items:
            # Initialize the shared predictor in the same RNG order as v3.
            del self.items
            self.item_dropout = 0.
            self.item_bias = nn.Parameter(torch.zeros(len(self.links)))
            self.bias_embed = nn.Linear(1, width, bias=False)
            nn.init.zeros_(self.bias_embed.weight)
        # Append independent self keys after the shared predictor's initialization.
        self.key_mean = nn.Linear(width, width)
        self.key_sigma = nn.Linear(width + 1, width)

    def public_graph(self):
        kc = self.kcs.weight
        items = 0. if self.rasch_items else self.items.weight
        if self.training and self.item_dropout:
            keep = F.dropout(items.new_ones((items.size(0), 1)), p=self.item_dropout)
            items = items * keep
        for name, layer in self.semantic.items():
            projected = layer(getattr(self, name))
            if name == "kc_text":
                kc = kc + projected
            else:
                items = items + projected
        kc = kc + self.neighbors @ kc
        return items + self.links @ kc, kc

    def _anchor(self, items, cov):
        weights = (cov >= 0).float()
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
        anchor = (items[cov.clamp_min(0)] * weights[..., None]).sum(1)
        bias_anchor = None
        if self.rasch_items:
            # Condition event writes without changing the public target bank.
            bias_anchor = (self.item_bias[cov.clamp_min(0)].detach() * weights).sum(1)
            anchor = anchor + self.bias_embed(bias_anchor[:, None])
        return anchor, bias_anchor, weights

    def prepare(self, b, *, graph=None, planning=False):
        items, kc = self.public_graph() if graph is None else graph
        cov = b["coverage"]
        anchor, bias_anchor, weights = self._anchor(items, cov)
        links = (self.links[cov.clamp_min(0)] * weights[..., None]).sum(1)
        public = anchor + self.sources(b["source"]) + self.time(b["event_day"].float().log1p()[:, None])
        y = b["outcome"]
        relation = self.relation(anchor).unflatten(-1, (2, -1))
        signed = torch.where((y == 1)[:, None], relation[:, 1], relation[:, 0])
        payload = torch.where((y >= 0)[:, None], signed, self.feature(b["features"]))
        token = (public + payload) * b["valid"][:, None]
        attention = {}
        if planning:
            # Index zero is a null token. The planner may retrieve a mate only
            # after proving that the query has already disclosed it.
            attention["paid_tokens"] = F.pad(token, (0, 0, 1, 0))
        if self.loops and self.m3_cross:
            # Project once per event. Pad after softplus so the null row is exactly zero.
            mean, scale, value = self.kv(token).chunk(3, -1)
            packed = torch.cat((mean, F.softplus(scale), value), -1)
            attention["root_kv"] = F.pad(packed, (0, 0, 1, 0))
        left, right = b["left"], b["right"]
        aux = token[right.clamp_min(0)] * (right >= 0)[:, None]
        message = self.message(torch.cat((token[left], aux), -1))
        mass = self.write(message).sigmoid().squeeze(-1) * b["valid"][left]
        prior_logits = self.prior_head(anchor).squeeze(-1)
        if self.rasch_items:
            prior_logits = prior_logits + bias_anchor
        stats = self.state.statistics(message, mass, y[left], y[left] >= 0, prior_logits[left].sigmoid())
        # Sum simultaneous writes before deriving a single gate per node.
        empty_base = "cold_start" in b and not torch.is_grad_enabled()
        if empty_base:
            n = len(b["segment"])
            a = self.state.empty_decay(b["delta"], b["local"])
            # Retain the original segmented log-product reduction and its fp64 order.
            logs = prefix_scan(a, stats.new_empty((n, 0)), b["segment"]).log_product
            totals = stats.new_zeros((), dtype=torch.float64).expand(n, stats.shape[-1])
            values = stats.new_zeros(()).expand_as(totals)
            empty = totals[:, None].expand(-1, 2, -1) if self.state.dual_timescale else totals
            prefix = Prefix(a, values, logs, empty, empty)
        else:
            edge = b["edge"]
            writes = stats[:, None] * (b["link"] * b["default"][:, None])[..., None]
            totals = stats.new_zeros((len(b["segment"]), stats.shape[-1]), dtype=torch.float64)
            totals = totals.index_add(0, edge.flatten().clamp_min(0), writes.flatten(0, 1).double())
            a, values = self.state.transition(totals.float(), b["delta"], b["local"])
            prefix = prefix_scan(a, values, b["segment"])
        return dict(items=items, kc=kc, public=public, links=links, prior_logits=prior_logits, **attention,
                    stats=stats, totals=totals, prefix=prefix, empty_base=empty_base)

    def _heads(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def _distribution(self, z, log_var, *, key=False):
        mean, sigma = (self.key_mean, self.key_sigma) if key else (self.mean, self.sigma)
        scale = F.softplus(sigma(torch.cat((z, log_var), -1)))
        return torch.cat((self._heads(mean(z)), self._heads(scale)), -1)

    def _attention_logits(self, query, key, tau):
        if self.m3_kernel == "dot":
            # Keep both projected coordinates, changing only their similarity.
            return (query @ key.transpose(-2, -1)) / query.size(-1) ** .5
        return self._w2_logits(query, key, tau)

    @staticmethod
    def _w2_logits(u_q, u_k, tau):
        """Diagonal Gaussian W2 squared using means and standard deviations."""
        q2 = u_q.square().sum(-1, keepdim=True)
        k2 = u_k.square().sum(-1).unsqueeze(-2)
        dist = (q2 + k2 - 2 * (u_q @ u_k.transpose(-2, -1))).clamp_min(0)
        return -F.softplus(tau)[None, :, None, None] * dist / (u_q.size(-1) // 2) ** .5

    def _cross_bias(self, overlap, age):
        return (self.w_kc[None, :, None, None] * overlap[:, None]
                - F.softplus(self.w_time)[None, :, None, None] * age[:, None, None])

    def _evidence(self, b, bank, actions, q):
        if "cold_start" in b:
            roots = self._roots(b, actions)
            if not roots.size(1):
                return None
            index = roots.clamp_min(0)
            seen = roots.ge(0)
        else:
            index = b["index"]
            if not index.size(1):
                return None
            seen = b["seen"]
            for action in actions:
                seen = seen | ((index == action[:, None]) & b["menu"])
        hypothetical = bank.get("hypothesis")
        if hypothetical is None:
            seen = seen & b["valid"][index]
            key_ids = (index + 1).masked_fill(~seen, 0)
        else:
            root, _, synthetic_key = hypothetical
            simulated = seen & (index == root[:, None])
            disclosed = (index + 1).masked_fill(~seen | simulated, 0)
            # A simulated binary answer is valid by construction. No unread
            # value, missingness flag or precomputed private KV enters this branch.
            seen = simulated | F.pad(b["valid"], (1, 0))[disclosed]
            key_ids = torch.where(simulated, synthetic_key[:, None], disclosed.masked_fill(~seen, 0))
        active = seen.any(1, keepdim=True)
        mask = torch.cat((~active, seen), 1)
        gather = F.pad(key_ids, (1, 0))
        mean, scale, value = bank["root_kv"][gather].chunk(3, -1)
        keys = torch.cat((self._heads(mean), self._heads(scale)), -1)
        overlap = q @ bank["links"][index].transpose(1, 2)
        age = (b["cutoff_day"][:, None] - b["event_day"][index]).clamp_min(0).log1p().float()
        bias = F.pad(self._cross_bias(overlap, age), (1, 0))
        return keys, self._heads(value), bias.masked_fill(~mask[:, None, None], -torch.inf), active

    @staticmethod
    def _roots(b, actions):
        """Canonicalize the selected set. Repeated/padded slots never add a write."""
        if not actions:
            return b["index"][:, :0]
        roots = torch.stack(actions, 1)
        slots = b["root_slot"][roots.clamp_min(0)]
        legal = b["menu"].gather(1, slots) & (b["index"].gather(1, slots) == roots)
        roots = roots.masked_fill(~legal, -1)
        if len(actions) == 1:
            return roots
        # Place mates next to each other without a [query, step, step] join.
        # For repeated roots retain the copy nearest its mate.
        mate = b["mate"][roots.clamp_min(0)]
        second = (mate >= 0) & (roots > mate)
        key = torch.where(second, 2*mate + 1, 2*roots)
        order = key.argsort(1)
        roots = roots.gather(1, order)
        same = roots[:, 1:] == roots[:, :-1]
        duplicate = torch.where(second.gather(1, order), F.pad(same, (1, 0)), F.pad(same, (0, 1)))
        return roots.masked_fill(duplicate, -1)

    @staticmethod
    def edits(b, actions):
        if not actions:
            return b["edit"], b["sign"]
        roots = ScanModel._roots(b, actions)
        safe = roots.clamp_min(0)
        mate = b["mate"][safe]
        # Query-private sets contain at most B roots. Only the answer carries
        # a joined write, at its original group, regardless of reveal order.
        adjacent = (roots[:, 1:] >= 0) & (mate[:, 1:] >= 0) & (mate[:, 1:] == roots[:, :-1])
        paired = F.pad(adjacent, (1, 0)) | F.pad(adjacent, (0, 1))
        views = torch.where(paired, b["joined"][safe], b["single"][safe])
        active = (roots >= 0) & (~paired | (b["left"][views] == roots))
        return torch.cat((b["edit"], views), 1), torch.cat((b["sign"], active.float()), 1)

    def history(self, b, bank, actions, *, candidate_kcs=False):
        end = b["policy_end"] if candidate_kcs else b["end"]
        nodes = b["policy_nodes"] if candidate_kcs else b["nodes"]
        return self._history(b, bank, actions, nodes, end)

    def _history(self, b, bank, actions, nodes, end):
        prefix = bank["prefix"]
        views, sign = self.edits(b, actions)
        if views.shape[1] == 0:
            missing = (end < 0)[..., None]
            if self.state.dual_timescale:
                missing = missing.unsqueeze(-1)
            return prefix.after[end.clamp_min(0)].masked_fill(missing, 0.).float()
        edges = b["edge"][views]
        # Each view has at most one edge to a given node. Match only the
        # common node and KCs touched by the current set of target items.
        match = ((b["node_id"][edges][:, None] == nodes[:, :, None, None])
                 & (edges[:, None] >= 0) & (sign[:, None, :, None] != 0))
        idx = torch.where(match, edges[:, None], -1).amax(-1)
        coeff = (match * b["link"][views][:, None]).sum(-1) * sign[:, None]
        stat_ids = views
        if "hypothesis" in bank:
            root, synthetic_stat, _ = bank["hypothesis"]
            stat_ids = torch.where(b["left"][views] == root[:, None], synthetic_stat[:, None], views)
            stat_ids = stat_ids.masked_fill(sign == 0, bank["null_stat"])
        change = coeff[..., None] * bank["stats"][stat_ids][:, None]
        # Sort sparse positions, coalescing all edits at a simultaneous group.
        rows, order = idx.sort(-1)
        first = torch.cat((torch.ones_like(rows[..., :1], dtype=torch.bool),
                           rows[..., 1:] != rows[..., :-1]), -1)
        dest = first.long().cumsum(-1) - 1
        rows = torch.full_like(idx, -1).scatter(-1, dest, rows)
        order = order[..., None].expand_as(change)
        diff = torch.zeros_like(change, dtype=torch.float64).scatter_add(
            -2, dest[..., None].expand_as(change), change.gather(-2, order).double())
        where = rows.clamp_min(0)
        empty_base = bank["empty_base"]
        new = (diff if empty_base else bank["totals"][where] + diff).float()
        a, values = self.state.transition(new, b["delta"][where], b["local"][where])
        return corrected(prefix, end, rows, a, values, empty_base=empty_base)

    def rollout_history(self, b, bank, actions):
        """Predictor and actor query the same prefix at two sets of node endpoints."""
        nodes = torch.cat((b["nodes"], b["policy_nodes"]), 1)
        ends = torch.cat((b["end"], b["policy_end"]), 1)
        states = self._history(b, bank, actions, nodes, ends)
        return states.split((b["nodes"].size(1), b["policy_nodes"].size(1)), 1)

    def _target_states(self, b, bank, actions, raw=None):
        s = self.history(b, bank, actions) if raw is None else raw
        if torch.is_grad_enabled() and not self.state.dual_timescale:
            tail, _ = self.state.transition(torch.zeros_like(s), b["tail"], b["nodes"] > 0)
        else:
            tail = self.state.empty_decay(b["tail"], b["nodes"] > 0)
        return s * tail[..., None]

    def _target_read(self, b, state):
        if self.state.dual_timescale:
            return self.state.read(state, b["nodes"] > 0)
        return self.state.read(state)

    def _base(self, personal):
        read = self.base_norm(personal)
        return self.base_final(read + self.base_ff(read))

    def _decode(self, personal, target_var, valid, evidence):
        z = self._base(personal)
        if not self.loops:
            return z
        log_var = target_var.log1p().unsqueeze(-1)
        allowed = valid[:, :, None] & valid[:, None, :]
        allowed = allowed | torch.eye(z.size(1), dtype=torch.bool, device=z.device)
        for _ in range(self.loops):
            query = self._distribution(z, log_var)
            key = self._distribution(z, log_var, key=True)
            scores = self._attention_logits(query, key, self.tau_self)
            weights = scores.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
            context = weights @ self._heads(self.self_value(z))
            update = self.self_out(context.transpose(1, 2).flatten(2))
            z = z + self.alpha_self.tanh() * update.masked_fill(~valid[..., None], 0.)
            if self.m3_cross and evidence is not None:
                keys, values, bias, active = evidence
                query = self._distribution(z, log_var)
                scores = self._attention_logits(query, keys, self.tau_cross) + bias
                context = scores.softmax(-1) @ values
                attn = self.out_proj(context.transpose(1, 2).flatten(2))
                attn = attn.masked_fill(~active[..., None], 0.)
                z = z + self.alpha_cross.tanh() * attn.masked_fill(~valid[..., None], 0.)
            z = z + self.alpha_ff.tanh() * self.loop_ff(self.loop_norm(z))
        return z

    @staticmethod
    def _direct(b, q):
        nodes = (b["nodes"][:, 1:] - 1).clamp_min(0)
        direct = q.gather(2, nodes[:, None].expand(-1, q.shape[1], -1))
        return nodes, direct * (b["nodes"][:, None, 1:] > 0)

    def _forecast(self, b, personal, q, nodes, direct, mu, var, loading, evidence):
        common = var[:, :1].sqrt() * (1 + (direct @ loading[:, 1:, None]).squeeze(-1))
        local_std = direct * var[:, None, 1:].sqrt()
        target_var = common.square() + local_std.square().sum(-1)
        z = self._decode(personal, target_var, b["targets"] >= 0, evidence)
        center = self.head(z).squeeze(-1)
        if self.rasch_items:
            ids = b["targets"].clamp_min(0)
            center = center + self.item_bias[ids].masked_fill(b["targets"] < 0, 0.)
        center = center + mu[:, :1] + (direct @ mu[:, 1:, None]).squeeze(-1)
        innovations = torch.zeros_like(q).scatter_add(2, nodes[:, None].expand_as(direct), local_std)
        return center, common, innovations, z

    def predict(self, b, bank, actions, *, return_states=False, history_state=None):
        """Optionally return the decayed state and readout for this same prefix's belief."""
        decayed = self._target_states(b, bank, actions, history_state)
        h, mu, var, loading = self._target_read(b, decayed)
        ids = b["targets"].clamp_min(0)
        public = bank["items"][ids]
        q = self.links[ids]
        nodes, direct = self._direct(b, q)
        local = direct @ h[:, 1:]
        student = h[:, :1].expand_as(public)
        update = self.inject(torch.cat((student, local), -1))
        gate = self.gate(torch.cat((public, update), -1)).sigmoid()
        personal = public if self.gate_only else public + self.inject_dropout(gate * update)
        evidence = self._evidence(b, bank, actions, q) if self.loops and self.m3_cross else None
        forecast = self._forecast(b, personal, q, nodes, direct, mu, var, loading, evidence)
        pred = (*forecast, personal, local)
        return (pred, (decayed, mu, var)) if return_states else pred

    def global_forecast(self, b, bank):
        ids = b["targets"].clamp_min(0)
        public, q = bank["items"][ids], self.links[ids]
        nodes, direct = self._direct(b, q)
        zero = public.new_zeros((*b["nodes"].shape, public.size(-1) + 4))
        if self.state.dual_timescale:
            zero = zero.unsqueeze(-2).expand(-1, -1, 2, -1)
        _, mu, var, loading = self._target_read(b, zero)
        return self._forecast(b, public, q, nodes, direct, mu, var, loading, None)[:3]

    def _public_menu(self, b, bank):
        """Cache overlap and sparse KC coordinates once per packed rollout."""
        if "public_menu" in bank:
            return bank["public_menu"]
        index = b["candidate_index"]
        # Column zero is the student edge. Retain only direct KC coordinates.
        edge = b["edge"][b["single"], 1:]
        nodes = (b["node_id"][edge.clamp_min(0)] - 1).clamp_min(0)
        weights = bank["links"].gather(1, nodes).masked_fill(edge < 0, 0.)
        nodes, weights = nodes[index], weights[index]
        target = self.links[b["targets"].clamp_min(0)]
        target = target.masked_fill((b["targets"] < 0)[..., None], 0.)
        support = target.new_zeros((*target.shape[:2], index.size(1)))
        for j in range(nodes.size(-1)):
            ids = nodes[:, None, :, j].expand_as(support)
            support.add_(target.gather(2, ids) * weights[:, None, :, j])
        total = support.sum(1)
        age = (b["cutoff_day"][:, None] - b["event_day"][index]).clamp_min(0).log1p().float()
        static = torch.stack((support.amax(1), total, age, b["shared_root"][index].float()), -1)
        static = static.masked_fill(~b["candidate_menu"][..., None], 0.)
        relevance = support / total[:, None].clamp_min(1e-12)
        bank["public_menu"] = static, relevance, nodes, weights
        return bank["public_menu"]

    @torch.no_grad()
    def belief(self, b, bank, actions, pred, p, global_p, *, states=None, policy_history=None):
        """Policy observations before the next read. Never use the target labels."""
        valid = b["targets"] >= 0
        pool = valid.float() / valid.sum(1, keepdim=True).clamp_min(1)
        target = (pool[:, None] @ pred[3]).squeeze(1)
        entropy = -(torch.xlogy(p, p) + torch.xlogy(1-p, 1-p)).masked_fill(~valid, 0.)
        if states is None:
            decayed = self._target_states(b, bank, actions)
            _, mean, var, _ = self._target_read(b, decayed)
        else:
            decayed, mean, var = states
        direct = b["nodes"][:, 1:] > 0
        local_var = (var[:, 1:] * direct).sum(1) / direct.sum(1).clamp_min(1)
        if self.state.dual_timescale:
            weight = (decayed[:, 0, :, 0] * self.state.mix_logits[0].softmax(-1)).sum(-1)
        else:
            weight = decayed[:, 0, 0]
        uncertainty = torch.stack(((pool * entropy).sum(1), entropy.amax(1), var[:, 0].log1p(),
                                   local_var.log1p(), weight.log1p()), -1)

        # Include non-target concepts so surprise uses the selected item's
        # prior mean. Unknown nodes retain the empty-state readout bias.
        s = self.history(b, bank, actions, candidate_kcs=True) if policy_history is None else policy_history
        nodes = b["policy_nodes"]
        h, local_mean, _, _ = self._kc_read(b, s)
        ids = (nodes-1).clamp_min(0)
        zeros = mean.new_zeros((len(mean), self.links.size(1)))
        bias = self.state.readout.bias[0]
        offsets = (local_mean-bias).masked_fill(nodes < 1, 0.)
        mu = torch.cat((mean[:, :1], bias + zeros.scatter_add(1, ids, offsets)), 1)
        norm = torch.linalg.vector_norm(h, dim=-1).masked_fill(nodes < 1, 0.)
        kc_norm = zeros.scatter_add(1, ids, norm)

        index = b["candidate_index"]
        static, relevance, sparse, weights = self._public_menu(b, bank)
        strength = kc_norm.gather(1, sparse.flatten(1)).reshape_as(weights)
        strength = (strength * weights).sum(-1)
        delta = ((p-global_p)[:, None] @ relevance).squeeze(1)
        roots = self._roots(b, actions)
        slots = b["root_slot"][roots.clamp_min(0)]
        seen = b["seen"].long().scatter_add(1, slots, (roots >= 0).long()) > 0
        mate = b["mate_slot"][index]
        paired = (mate >= 0) & seen.gather(1, mate.clamp_min(0))
        counts = p.new_zeros((len(p), self.sources.num_embeddings))
        counts.scatter_add_(1, b["source"][b["index"]], seen.to(p))
        reads = counts.gather(1, b["source"][index]).log1p()
        dynamic = torch.stack((paired.float(), reads, strength, delta), -1)
        dynamic = dynamic.masked_fill(~b["candidate_menu"][..., None], 0.)
        return dict(target=target, uncertainty=uncertainty, dynamic=dynamic, static=static, mu=mu)

    @torch.no_grad()
    def surprise(self, b, bank, belief, root):
        """Answer self-information using only the pre-reveal belief and public item."""
        root = self._roots(b, [root]).squeeze(1)
        safe = root.clamp_min(0)
        mu = belief["mu"]
        logit = bank["prior_logits"][safe] + mu[:, 0] + (bank["links"][safe] * mu[:, 1:]).sum(-1)
        y = b["outcome"][safe]
        value = F.softplus(torch.where(y == 1, -logit, logit))
        return value.masked_fill((root < 0) | (y < 0), 0.)

    def _kc_read(self, b, s):
        """Apply the same local terminal decay and readout to candidate KC endpoints."""
        if self.state.dual_timescale:
            local = torch.ones_like(b["policy_nodes"], dtype=torch.bool)
            decay = self.state.empty_decay(b["policy_tail"], local)
            return self.state.read(s * decay[..., None], local)
        decay = (-b["policy_tail"] / self.state.log_tau[-1].exp()).exp().clamp(self.state.epsilon, 1.)
        return self.state.read(s * decay[..., None])
