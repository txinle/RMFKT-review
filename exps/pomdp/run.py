"""Stage-wise development runner. No test paths, test switches or final test hook."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass, field
from io import StringIO
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from exps.coordination.scan_store import write_text
from metrics.factors import FactorScorer
from models.rmfkt.pomdp_policy import EvidenceScorer, PomdpPolicy
from models.rmfkt.scan import ScanModel
from .warmup import prefix_actions
from .data import Development
from .episode import EXTRA, collect, prepare_window, replay
from .imitation import FitTeacher, Imitation
from .planning import DEFAULT_TOP_M
from .report import Journal, calibrate
from .validation import ValidationCache, evaluate, measure_gain


DATASETS = ("eda", "eedi", "ednet_kt3", "ednet_kt4")


@dataclass(frozen=True)
class Config:
    """RMFKT training configuration."""
    seed: int = 0
    width: int = 64
    warmup_epochs: int = 12
    imitation_epochs: int = 4
    ppo_epochs: int = 8
    mini_epochs: int = 2
    episode_batch: int = 128
    response_batch: int = 1024
    students_per_batch: int = 16

    budget: int = field(default=8, init=False)
    base_ratio: float = field(default=0., init=False)
    loops: int = field(default=2, init=False)
    tau_0: float = field(default=1., init=False)
    m3_cross: bool = field(default=False, init=False)
    m3_kernel: str = field(default="dot", init=False)
    dual_timescale: bool = field(default=True, init=False)
    score_aware_stop: bool = field(default=True, init=False)
    planning_cache: bool = field(default=True, init=False)
    lookahead_top_m: int = field(default=DEFAULT_TOP_M, init=False)
    imitation_teacher: str = field(default="bald", init=False)
    ppo_init: str = field(default="bald", init=False)
    critic_warmup_epochs: int = field(default=1, init=False)
    ppo_actor_lr: float = field(default=.0001, init=False)
    ppo_kl_coef: float = field(default=.05, init=False)

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"invalid {name}")
        if self.width % 4:
            raise ValueError("width must be divisible by four")
        if self.ppo_epochs <= self.critic_warmup_epochs:
            raise ValueError("leave at least one PPO actor epoch")


def _entropy_weight(cfg, epoch):
    """Only the entropy bonus decays, starting at the first actor update."""
    step = max(0, epoch - cfg.critic_warmup_epochs - 1)
    last = max(cfg.ppo_epochs - cfg.critic_warmup_epochs - 1, 1)
    return .01 - .009 * step / last


def _update(net, opt, objective):
    opt.zero_grad(set_to_none=True)
    objective.backward()
    groups = ((net.actor_parameters(), net.critic.parameters())
              if isinstance(net, PomdpPolicy) else (net.parameters(),))
    norms = []
    for params in groups:
        with_grad = [p for p in params if p.grad is not None]
        if with_grad:
            norms.append(nn.utils.clip_grad_norm_(with_grad, 1.))
    if not torch.isfinite(torch.stack([objective.detach(), *norms])).all():
        raise FloatingPointError("non-finite training loss or gradient")
    opt.step()


def _train(data, model, scorer, net, optimizer, cfg, stage, epoch, price, *, teacher=None,
           ref_reader=None, kl_totals=None):
    warm = stage == "warmup"
    model.train(warm).requires_grad_(warm)
    net.train()
    graph = None if warm else model.public_graph()
    stats = []
    critic_only = stage.startswith("ppo") and epoch <= cfg.critic_warmup_epochs
    if stage.startswith("ppo"):
        for param in net.actor_parameters():
            param.requires_grad_(not critic_only)
    beta = _entropy_weight(cfg, epoch)
    if warm:
        prior_scale = cfg.tau_0 / (2. * data.fit_ess_r())
        item_W = data.fit_item_weights().to(model.item_bias)
        inv_W = torch.where(item_W > 0, 1. / item_W.clamp_min(1e-12), 0.)
    for b, weights, _ in data.batches("fit", epoch, training=True, warmup=warm):
        if warm:
            actions = prefix_actions(b, cfg.budget, "mixed", model.links)
            bank = model.prepare(b)
            pred = model.predict(b, bank, actions)
            losses = scorer(*pred[:3], b["labels"], b["shared"])[0]
            objective = (losses * weights).sum()
            obs = ~b["labels"].isnan()
            n_obs = obs.sum(1, keepdim=True).clamp_min(1)
            resp_w = (weights[:, None] / n_obs).masked_fill(~obs, 0.)
            tgt = b["targets"].clamp_min(0)
            prior_pen = prior_scale * (resp_w * inv_W[tgt] * model.item_bias[tgt].square()).sum()
            objective = objective + prior_pen
            del bank
            _update(model, optimizer, objective)
        elif stage == "imitation":
            ce = net.train_window(model, scorer, b, prepare_window(model, scorer, b, graph), weights,
                                  cfg, teacher, optimizer)
            stats.append(torch.stack((ce, weights.sum())))
            continue
        else:
            frozen = prepare_window(model, scorer, b, graph)
            trace, out = collect(model, scorer, b, net, cfg.budget, price, training=True,
                                 prepared=frozen)
            for mini in range(cfg.mini_epochs):
                # The first replay measures the policy that collected this window.
                loss = replay(net, trace, weights, beta, ref_reader=ref_reader, kl_coef=cfg.ppo_kl_coef,
                              critic_only=critic_only, kl_totals=kl_totals if mini == 0 else None)
                _update(net, optimizer, loss)
            losses = out["loss"]
        stats.append(torch.stack(((losses.detach()*weights).sum(), weights.sum())))
    num, den = torch.stack(stats).sum(0).tolist()
    return num / den


def _policy(cfg, device):
    return PomdpPolicy(cfg.width, cfg.width + EXTRA, score_aware_stop=cfg.score_aware_stop).to(device)


def _network(model, stage, cfg, device, *, lr_item=None):
    if stage == "warmup":
        if lr_item is None:
            raise ValueError("Rasch warmup requires the fit-window learning rate")
        gates = [model.alpha_self, model.alpha_cross, model.alpha_ff]
        excluded = {model.item_bias, *gates}
        groups = [
            dict(params=[model.item_bias], lr=lr_item, weight_decay=0.),
            dict(params=[p for p in model.parameters() if p not in excluded], weight_decay=.0001),
            dict(params=gates, weight_decay=0.),
        ]
        return model, torch.optim.AdamW(groups, lr=.001)
    net = _policy(cfg, device)
    return net, torch.optim.AdamW([dict(params=net.actor_parameters(), lr=cfg.ppo_actor_lr),
                                   dict(params=net.critic.parameters(), lr=.001)], weight_decay=0.)


def _select_reader(net, epoch, metrics, selected, weights):
    """Keep independent winners without changing the networks being trained."""
    for name, val in metrics.items():
        score = val.get("score", val["nll"])
        previous = selected.get(name, {}).get("val", {})
        if score < previous.get("score", previous.get("nll", math.inf)):
            selected[name] = dict(epoch=epoch, val=val)
            for key, tensor in net[name].state_dict().items():
                weights[f"{name}.{key}"] = tensor.detach().cpu().clone()


def _check_development_run(journal):
    """Do not add a dataset or replace a summary in another run's directory."""
    config = journal.header["config"]
    records = list(journal.folder.glob("*/result.json"))
    if not records and not journal.last.exists() and (
            (journal.folder / "summary.csv").exists() or any(journal.last.parent.parent.glob("*/*.pt"))):
        raise FileExistsError("RMFKT requires an independent run id")
    for path in records:
        if path == journal.path and journal.last.exists():
            # Resume checks the exact private header before repairing a stale public file.
            continue
        # Only inspect headers here. A historical run can contain later evaluations.
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith('  "config": '):
                    previous = json.loads(line.partition(": ")[2].strip().removesuffix(","))
                    break
                if line.startswith('  "epochs":'):
                    raise ValueError("missing development config")
            else:
                raise ValueError("not a development journal")
        if any(previous.get(k) != v for k, v in config.items()):
            raise ValueError("run id already belongs to another configuration")


def execute(root, run, dataset, cfg, device, *, resume=False, inputs=None):
    j = Journal(root, run, dataset, asdict(cfg))
    log = j.last.parent.parent / "logs" / f"{dataset}.log"
    if dataset not in DATASETS:
        raise ValueError("unknown dataset")
    if not resume and any(p.exists() for p in (j.path, j.last, j.winner, log)):
        raise FileExistsError("run exists; use --resume with identical settings")
    _check_development_run(j)
    torch.manual_seed(cfg.seed)
    data = Development(inputs or root, dataset, cfg.base_ratio, device, cfg.seed,
                       cfg.episode_batch, cfg.response_batch, cfg.students_per_batch)
    batches = sum(1 for _ in data.batches("fit", 1, training=True, warmup=True))
    if not batches:
        raise ValueError("Rasch warmup requires at least one fit window")
    lr_item = cfg.tau_0 ** -.5 / batches
    fit_info = dict(item_prior="additive_sparse_map", fit_ess_r=data.fit_ess_r(),
                    warmup_batches_per_epoch=batches, lr_item=lr_item)
    j.header["config"].update(fit_info)
    j.header["students"] = dict(fit=len(data.fit), validation=len(data.validation))
    model = ScanModel(data.graph, data.spec["behavior_width"], len(data.spec["sources"]),
                      cfg.width, loops=cfg.loops, rasch_items=True, dual_timescale=cfg.dual_timescale,
                      m3_cross=cfg.m3_cross, m3_kernel=cfg.m3_kernel).to(device)
    scorer = FactorScorer(data.graph.links.shape[1], seed=cfg.seed).to(device)
    stages = [("warmup", cfg.warmup_epochs),
              ("imitation", cfg.imitation_epochs)]
    stages.extend((f"ppo{i}", cfg.ppo_epochs) for i in range(3))
    saved = j.load_last() if resume else None
    if resume and saved is None:
        raise FileNotFoundError("no last.pt for this run")
    if j.summary is not None:
        return j.summary
    archive = {} if saved is None else saved["archive"]
    summary = dict(policies=[]) if saved is None else saved["summary"]
    if "warmup" in archive:
        model.load_state_dict(archive["warmup"])
        model.eval().requires_grad_(False)
    B = cfg.budget
    validation_cache = ValidationCache(data, model, scorer, planning=cfg.planning_cache)

    def assess(method, policy=None, **kw):
        if not next(model.parameters()).requires_grad:
            kw["cache"] = validation_cache
        curve = evaluate(data, model, scorer, policy, B, method, seed=cfg.seed+104729, **kw)
        for metrics in curve.values():
            metrics.pop("students", None)
            metrics.pop("scored_students", None)
        return curve

    def finish_warmup(best):
        model.zero_grad(set_to_none=True)
        summary["m3_gates"] = {
            name: (getattr(model, f"alpha_{name}").detach().tanh().abs().mean().item()
                   if cfg.loops and (name != "cross" or cfg.m3_cross) else None)
            for name in ("self", "cross", "ff")
        }
        j.publish_gates(summary["m3_gates"])
        summary.update(warmup_epoch=best["epoch"], lengths=best["lengths"])
        gains = measure_gain(data, model, scorer, B, cfg.seed + 104729)
        summary.update(calibrate(**gains))

    for stage, epochs in stages:
        if stage in archive:
            continue
        # Each cost starts from the same actor initialization and sampling stream.
        torch.manual_seed(cfg.seed + 31)
        ref_reader = None
        if stage == "warmup":
            net, opt = _network(model, stage, cfg, device, lr_item=lr_item)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda step: .1 + .9 * .5 * (1. + math.cos(math.pi * step / epochs)))
        elif stage == "imitation":
            initial = _policy(cfg, device)
            net = Imitation(initial, (), fixed=True)
            opt, scheduler = net.optimizer(), None
        else:
            net, opt = _network(model, stage, cfg, device)
            scheduler = None
            if stage.startswith("ppo"):
                # Rebuild the reference from the selected clone before restoring the live policy.
                prefix = "imitation_fixed."
                net.reader.load_state_dict({k.removeprefix(prefix): v for k, v in archive["imitation"].items()
                                            if k.startswith(prefix)})
                ref_reader = deepcopy(net.reader).eval().requires_grad_(False)
        selected, winners = {}, {}
        composite = stage == "imitation"
        teacher = None
        start_epoch = 1
        if saved is not None and saved["stage"] == stage:
            net.load_state_dict(saved["network"])
            opt.load_state_dict(saved["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(saved["scheduler"])
            if composite:
                selected, winners = saved["selected"], saved["winners"]
            start_epoch = j.rows[-1]["epoch"] + 1
            # Restore the stream after initialization consumed random numbers.
            j.load_last()
        price = summary["lambdas"][int(stage[-1])] if stage.startswith("ppo") else 0.
        for epoch in range(start_epoch, epochs+1):
            start = perf_counter()
            if data.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(data.device)
            if stage == "imitation" and teacher is None:
                teacher = FitTeacher(data, model, scorer, B, kind=cfg.imitation_teacher,
                                     top_m=cfg.lookahead_top_m)
            options = {"teacher": teacher} if stage == "imitation" else {}
            if ref_reader is not None:
                kl_totals = torch.zeros(2, dtype=torch.float64, device=device)
                options = dict(ref_reader=ref_reader, kl_totals=kl_totals)
            train = _train(data, model, scorer, net, opt, cfg, stage, epoch, price, **options)
            row = dict(stage=stage, epoch=epoch, train_nll=train)
            if stage == "warmup":
                curve = assess("uniform")
                fields = ("nll", "auc", "marg", "ece", "brier", "cost", "macro_auc")
                row["lengths"] = {str(k): {name: v[name] for name in fields} for k, v in curve.items()}
                val = curve[B]
                score = sum(v["nll"] for v in curve.values()) / len(curve)
            elif stage == "imitation":
                row.update(train_nll=None, train_ce=train)
                metrics = {}
                curve = assess("imitation_fixed", net["imitation_fixed"], diagnostics=False)
                mean_nll = sum(curve[k]["nll"] for k in range(1, B+1)) / B
                metrics["imitation_fixed"] = dict(score=mean_nll, **curve[B])
                row["imitation_fixed"] = metrics["imitation_fixed"]
                _select_reader(net, epoch, metrics, selected, winners)
                row["selected"] = dict(selected)
                val, score = metrics["imitation_fixed"], None
            else:
                val = assess("ppo", net, cost=price, diagnostics=False)[B]
                score = val["nll"] + price*val["cost"]
                row["penalty"] = price
                beta = _entropy_weight(cfg, epoch)
                total, decisions = kl_totals.tolist()
                row.update(kl_coef=cfg.ppo_kl_coef, beta_read=beta, beta_stop=beta,
                           critic_warmup=epoch <= cfg.critic_warmup_epochs,
                           mean_kl_read=total / decisions if decisions else None)
            row.update(val=val, score=score, sec=perf_counter()-start)
            if data.device.type == "cuda":
                row["peak_mib"] = torch.cuda.max_memory_allocated(data.device)/2**20
            if scheduler is not None:
                scheduler.step()
            state = dict(stage=stage, network=net.state_dict(), optimizer=opt.state_dict(),
                         archive=archive, summary=summary)
            if scheduler is not None:
                state["scheduler"] = scheduler.state_dict()
            if composite:
                state.update(selected=selected, winners=winners)
            j.record(row, state, score)
        winner = j.load_best()
        net.load_state_dict(winner["network"])
        archive[stage] = winner["network"]
        model.eval().requires_grad_(False)
        if stage == "warmup":
            finish_warmup(j.best)
        elif stage == "imitation":
            summary["reader_epoch"] = selected["imitation_fixed"]["epoch"]
        else:
            selected_val = dict(j.best["val"])
            summary["policies"].append(dict(epoch=j.best["epoch"], penalty=price, **selected_val))
    j.finish(summary, archive=archive)
    selected = summary["lengths"][str(B)]
    auc = "NA" if selected["auc"] is None else f"{selected['auc']:.5f}"
    policies = "".join(f" PPO{i}@{p['epoch']} nll={p['nll']:.5f} cost={p['cost']:.5f}"
                       for i, p in enumerate(summary["policies"]))
    j.log(f"[{dataset} | RMFKT complete] Warmup Best Ep {summary['warmup_epoch']:02d} "
          f"Uniform{B} nll={selected['nll']:.5f} auc={auc} "
          f"fit_gain={summary['fit_gain']:.5f} source={summary['calibration_source']}{policies}")
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--inputs", type=Path, default=Path.cwd())
    return p


def main(argv=None):
    args = vars(parser().parse_args(argv))
    execute(Path.cwd(), cfg=Config(seed=args.pop("seed")), **args)
