# DINO-WM's PushT eval on a 12 GB GPU, and a test of its early stop

[DINO-WM](https://github.com/gaoyuezhou/dino_wm) plans with a world model learned on top of frozen DINOv2 features. This
repo has three things built around its PushT planning eval:

1. **A measurement.** DINO-WM's planner stops searching as soon as its current plan works in the real simulator, provided
   every episode in the batch succeeds. When episodes are evaluated one at a time, this could raise the success rate.
   It did not for the published weights (28 of 30 with and without the stop), but it did for the two full-data predictors we
   trained ourselves (28 with and 24 without, 26 with and 23 without). See [NOTE_eval_protocol.md](NOTE_eval_protocol.md).
2. **A way to run the eval on one 12 or 16 GB GPU:** four small patches, a runner that evaluates one episode at a time,
   and our result for every episode to check yours against.
3. **A second route to the predictor:** encode the dataset once, train upstream's predictor from the cached features, and
   plan with upstream's own `plan.py`. It matches the published weights in validation loss, and in success rate under
   upstream's scoring, but not when only final plans count.

This is not a fork. You clone upstream yourself and apply the patches. We are not affiliated with the DINO-WM authors.

## Results

PushT planning success on the same 30 episodes (seeds 1 to 30). LENIENT is upstream's code with one episode per batch.
STRICT is the same with the early stop switched off.

| model | LENIENT | STRICT | solved only with the stop |
|---|---|---|---|
| published weights | 28/30 = 0.93 [0.79, 0.98] | 28/30 = 0.93 [0.79, 0.98] | none |
| our predictor (`m3_dinov2_bf16_s0`) | 28/30 = 0.93 [0.79, 0.98] | 24/30 = 0.80 [0.63, 0.91] | seeds 6, 8, 10, 22 |
| the same, trained in fp32 (`m3_dinov2_fp32_s0`) | 26/30 = 0.87 [0.70, 0.95] | 23/30 = 0.77 [0.59, 0.88] | seeds 6, 13, 25 |

Brackets are 95 % Wilson intervals. Neither drop is statistically significant (exact McNemar p = 0.125 and 0.25).

More results, including the retrained predictors and what each run cost, are in [RESULTS.md](RESULTS.md).

## Hardware

| | RTX 4070 Ti, 12 GB | RTX A4000, 16 GB |
|---|---|---|
| peak memory allocated by PyTorch | 7.8 to 8.2 GB | same |
| whole card in use, desktop included | up to 11.3 of 12.0 GB | not recorded |
| one CEM step (300 candidate plans) | 5.7 s | 12.8 s |
| 30 episodes LENIENT, published weights | 36 min | not recorded |
| 30 episodes STRICT, published weights | 98 min | not run |

- These numbers are for `PLAN_WM_CHUNK=128`, the default. **On a 12 GB card, close other GPU programs first.** If you still
  run out of memory, set `PLAN_WM_CHUNK=64`, which needs 4 to 6 GB.
- Run one eval per GPU. A single episode already keeps the GPU fully busy.
- `n_evals=50`, the value in upstream's PushT config, did not fit on the 16 GB card: it ran out of memory in the planner,
  and after patching that, in the evaluator. One CEM step over 50 episodes also took about 9 minutes there.

## Setup

Tested on Ubuntu with an NVIDIA driver, conda, and about 25 GB of free disk. MuJoCo is not needed for PushT. Run everything
from the root of this repo.

**1. Upstream code, at the commit we used, with the patches** (what they do: [patches/README.md](patches/README.md))

```bash
git clone https://github.com/gaoyuezhou/dino_wm
git -C dino_wm checkout 0a9492fa12044b852ae9e001cc74604b79c8bb0c
git -C dino_wm apply "$PWD"/patches/*.patch
```

**2. Python environment**, as upstream specifies it (about 10 GB)

```bash
conda env create -f dino_wm/environment.yaml
conda activate dino_wm
python scripts/smoke_pusht.py     # the simulator works; no GPU, weights or data needed
```

`env/requirements_dino_wm.txt` lists the package versions we ended up with.

**3. DINOv2 code and weights.** `torch.hub` cannot download the pinned commit by itself, so put it in the hub cache:

```bash
HUB="${TORCH_HOME:-$HOME/.cache/torch}/hub"
mkdir -p "$HUB/facebookresearch_dinov2_81b2b64" "$HUB/checkpoints"
git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/dinov2 dinov2_src
git -C dinov2_src archive 81b2b64 | tar -x -C "$HUB/facebookresearch_dinov2_81b2b64"
rm -rf dinov2_src
wget -c -O "$HUB/checkpoints/dinov2_vits14_pretrain.pth" https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
echo "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9  $HUB/checkpoints/dinov2_vits14_pretrain.pth" | sha256sum -c -
```

**4. PushT dataset and published weights** (3.7 GB to download), from the OSF page linked in upstream's README

```bash
source scripts/paths.sh           # sets PLAN_DATA_ROOT and DATASET_DIR, see "Paths" below
KEY="view_only=a56a296ce3b24cceaf408383a175ce28"
mkdir -p "$PLAN_DATA_ROOT/downloads" "$DATASET_DIR"
wget -c -O "$PLAN_DATA_ROOT/downloads/outputs.zip"     "https://osf.io/download/xvzs4/?$KEY"
wget -c -O "$PLAN_DATA_ROOT/downloads/pusht_noise.zip" "https://osf.io/download/k2d8w/?$KEY"
(cd "$PLAN_DATA_ROOT/downloads" && sha256sum -c) <<'EOF'
425b0d8c2a4194d3ec996b553575f69409aa5714176b063d8401789db9179482  outputs.zip
442f5dee246edf670964ed7bdecd248683cd6d00580fa0e4d458abb53f92da08  pusht_noise.zip
EOF
unzip -q "$PLAN_DATA_ROOT/downloads/outputs.zip"     -x '__MACOSX/*' -d "$PLAN_CKPT_BASE"
unzip -q "$PLAN_DATA_ROOT/downloads/pusht_noise.zip" -x '__MACOSX/*' -d "$DATASET_DIR"
```

## Reproduce the sanity eval

With the `dino_wm` environment active:

```bash
scripts/reproduce_sanity_eval.sh
```

It runs the published weights on 30 episodes with upstream's scoring and compares each episode with ours. Expect 28 of 30
solved, with seeds 2 and 9 failing, after about 36 minutes on an RTX 4070 Ti. `scripts/reproduce_sanity_eval.sh 30 3` is a
one-minute test. An interrupted run continues where it stopped.

Our two GPUs solved the same episodes and agreed on every distance to at least six digits. Another GPU model may round
differently, which can change single episodes.

## Compare the two rules

```bash
scripts/launch_detached.sh results/runs/protocol_gap.log scripts/run_protocol_gap.sh
```

This runs LENIENT and STRICT for the published weights and writes the comparison and the figure to
`results/runs/protocol_gap/`. It keeps running if you close the terminal. To score any other checkpoint STRICT, set
`PLAN_CEM_CHECK=0` and call `scripts/eval_pusht_perep.sh`.

## Evaluate our own predictors

Our four checkpoints are attached to the
[v1.0 release](https://github.com/wakasturner/dino-wm-pusht-12gb/releases/tag/v1.0), about 85 MB each. For the main one:

```bash
source scripts/paths.sh
wget -c -P "$PLAN_DATA_ROOT/downloads" https://github.com/wakasturner/dino-wm-pusht-12gb/releases/download/v1.0/m3_dinov2_bf16_s0.zip
(cd "$PLAN_DATA_ROOT/downloads" && sha256sum -c --ignore-missing "$REPO_ROOT/env/checkpoints.sha256")
unzip -q "$PLAN_DATA_ROOT/downloads/m3_dinov2_bf16_s0.zip" -d "$PLAN_CKPT_BASE"
scripts/launch_detached.sh results/runs/m3.log scripts/run_protocol_gap.sh m3_dinov2_bf16_s0
```

That takes about three hours for both rules. Then compare with ours:

```bash
python scripts/check_against_reference.py results/runs/m3_dinov2_bf16_s0_strict --rule STRICT --model m3_dinov2_bf16_s0
```

The others are `m3_dinov2_fp32_s0`, `m5_dinov2_bf16_n2048` and `m5_siglip_bf16_n2048`. The two `m5` models were evaluated on
seeds 1 to 10 (`SEEDS="1 2 3 4 5 6 7 8 9 10"`). The SigLIP one needs its own environment, see [below](#siglip-environment).

## How our eval differs from upstream's defaults

| | upstream's PushT config | here |
|---|---|---|
| episodes per batch | 50 | 1, because of memory. This can change the score: see the note |
| MPC rounds | unlimited, until every episode is solved | at most 3, otherwise unsolvable episodes never end |
| episodes | 50 from seed 99 | 30, seeds 1 to 30 |
| candidate plans per world-model call | 300 | 128 at a time; same result up to rounding |
| DINOv2 code | latest | commit `81b2b64`, the newest that runs on the pinned Python 3.9 |

Everything else is upstream's: the planner, its settings, the success criterion, and `plan.py` itself.

## Known limits

- PushT only, 30 episodes, and one training seed per model. At this size, a success rate of 0.9 has a 95 % interval of
  roughly 0.75 to 0.97.
- We never ran a batched eval. STRICT shows what happens when the early stop does not fire; it is not a measured batch.
- The training scripts were used on the 16 GB card and have not been run again on the 12 GB card.
- Training from cached features needs disk space: about 328 GiB for DINOv2 on the full PushT training set.
- Retraining our predictors gives similar models, not bit-identical ones. For our exact numbers use the released checkpoints.

## Paths

Everything large lives in `data/` in this repo unless you set these. `scripts/harness/paths.py` has the full list.

| variable | default |
|---|---|
| `DINO_WM_ROOT` | `dino_wm/` |
| `PLAN_DATA_ROOT` | `data/` |
| `DATASET_DIR` | `$PLAN_DATA_ROOT/datasets` |
| `PLAN_CKPT_BASE` | `$PLAN_DATA_ROOT` (checkpoints are in `outputs/<model>/` below it) |
| `PLAN_CACHE_ROOT` | `$PLAN_DATA_ROOT/cache` |
| `PLAN_RESULTS_ROOT` | `results/runs/` |
| `PLAN_PYTHON` | `python` |

## What is in here

| | |
|---|---|
| [NOTE_eval_protocol.md](NOTE_eval_protocol.md) | the early stop: what it does, what we measured |
| [RESULTS.md](RESULTS.md), `results/protocol_gap/` | all results; one row per episode in `episodes.csv` |
| `patches/` | the four upstream patches |
| `scripts/reproduce_sanity_eval.sh`, `run_protocol_gap.sh`, `eval_pusht_perep.sh` | run the evals |
| `scripts/plan_with_vram.py` | wrapper around upstream's `plan.py`: switches the rule, records memory and every plan |
| `scripts/compare_protocols.py`, `replay_plans.py`, `plot_protocol_gap.py`, `compare_evals.py`, `check_against_reference.py` | analysis |
| `scripts/cache_features.py`, `train_predictor.py`, `train_models.sh`, `harness/` | feature cache and predictor training |
| `scripts/verify_cache.py`, `val_loss_ckpt.py`, `test_fast_attention.py` | checks of the training path |
| `env/` | installed package versions |

### SigLIP environment

The SigLIP arm needs newer `transformers` in a second environment on top of the first:

```bash
python -m venv --system-site-packages envs/dino_wm_siglip
envs/dino_wm_siglip/bin/python -m pip install transformers==4.44.2 tokenizers==0.19.1
```

Then set `PLAN_PYTHON=$PWD/envs/dino_wm_siglip/bin/python`. Its weights are
[google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224) at revision `7fd15f06`;
put `config.json` and `model.safetensors` in `$PLAN_DATA_ROOT/weights/siglip-base-patch16-224/`.

## License and credits

The planner, world model and simulator are the work of the
[DINO-WM](https://github.com/gaoyuezhou/dino_wm) authors (Zhou, Pan, LeCun and Pinto,
[arXiv 2411.04983](https://arxiv.org/abs/2411.04983)). Their code is MIT-licensed. The patches and
`scripts/harness/fast_attention.py` contain parts of it, so its license text is included as
[LICENSE.dino_wm](LICENSE.dino_wm).

Everything else in this repo is MIT-licensed too: see [LICENSE](LICENSE).
