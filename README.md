# RMFKT

RMFKT selects released historical responses under a limited read budget and predicts responses to the current group of exercises.

## Requirements

Create a Python 3.12 environment and run these commands from the repository root (Bash):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data Preprocess

See the [data processing protocol](DATA_PROTOCOL.md) for dataset versions, student splits, and evidence visibility.

Obtain the matching frozen RMFKT data bundle. This repository does not include student data or pretrained weights. Set `INPUTS` to the directory containing `data/` and keep all files listed in the original manifests. For Eedi, the bundle includes `data/manifest.json` and `data/eedi/{manifest.json,graph.pt,queries.zip}`.

If the matching development interface is not already present, build it in a writable copy of the input directory:

```bash
INPUTS=/path/to/inputs
python -m data_process.common.rmfkt_interface --data "$INPUTS/data" --output "$INPUTS/data_process/work/rmfkt-interface-v1" --dataset eedi
```

Supported datasets are `eda`, `eedi`, `ednet_kt3`, and `ednet_kt4`. Either EdNet view requires both paired packages.

## Experiments

### Training

```bash
python -m exps.pomdp --inputs "$INPUTS" --dataset eedi --run eedi01 --seed 0 --device cpu
```

Use `--device cuda` with a CUDA-enabled PyTorch build. Use a new run name for a new experiment, or add `--resume` with the original inputs and settings to resume. This command trains on the development training split and selects weights on validation. Metrics go to `results/eedi01/`; logs and checkpoints go to `runs/eedi01/`.

### Prediction

After training, set `inputs`, `device`, and `run` to the values used above. This example loads the first PPO policy and its matching read cost, then prints valid target probabilities for the first validation batch.

```python
from pathlib import Path
import torch
from exps.coordination.scan_store import load_checkpoint
from exps.pomdp.run import Config, Development, FactorScorer, ScanModel, _policy, collect

inputs, device, run = Path("/path/to/inputs"), "cpu", "eedi01"
cfg = Config(seed=0)
data = Development(inputs, "eedi", cfg.base_ratio, device, cfg.seed,
                   cfg.episode_batch, cfg.response_batch, cfg.students_per_batch)
saved = load_checkpoint(Path("runs") / run / "eedi" / "last.pt")
weights = saved["state"]["archive"]
model = ScanModel(data.graph, data.spec["behavior_width"], len(data.spec["sources"]),
                  cfg.width, loops=cfg.loops, rasch_items=True,
                  dual_timescale=cfg.dual_timescale, m3_cross=cfg.m3_cross,
                  m3_kernel=cfg.m3_kernel).to(device)
scorer = FactorScorer(data.graph.links.shape[1], seed=cfg.seed).to(device)
policy = _policy(cfg, device)
model.load_state_dict(weights["warmup"])
policy.load_state_dict(weights["ppo0"])
model.eval()
policy.eval()
batch, _, _ = next(data.batches("validation"))
with torch.no_grad():
    _, out = collect(model, scorer, batch, policy, cfg.budget, saved["summary"]["lambdas"][0])
    print(out["p"][out["target_mask"]].cpu())
```
