# Results

PushT planning success of DINO-WM world models. One 12 GB GPU (RTX 4070 Ti) unless a row says 16 GB (RTX A4000). Upstream
code at `0a9492f` with the patches in `patches/`. How to run it: [README.md](README.md).

**Setup of every eval here:** upstream's `plan.py` with `conf/plan_pusht.yaml` (CEM inside MPC, 30 CEM steps, 300
samples, best 30 kept, goal 5 world-model steps ahead on a dataset trajectory), one episode per batch, at most 3 MPC rounds,
seeds 1 to 30 (1 to 10 where stated). The same seed is the same start and goal for every model.

**Two scoring rules** ([NOTE_eval_protocol.md](NOTE_eval_protocol.md)):
- **LENIENT:** upstream's code as it is. CEM stops at the first step whose plan works in the simulator.
- **STRICT:** that check is off. Each MPC round is judged only on the plan CEM returns after all 30 steps.

## 1. LENIENT vs STRICT (2026-12-26 to 28)

| model | episodes | LENIENT | STRICT | solved only LENIENT | solved only STRICT | McNemar p |
|---|---|---|---|---|---|---|
| published weights | 30 | 28 = 0.93 [0.79, 0.98] | 28 = 0.93 [0.79, 0.98] | none | none | 1 |
| ours, `m3_dinov2_bf16_s0` | 30 | 28 = 0.93 [0.79, 0.98] | 24 = 0.80 [0.63, 0.91] | 6, 8, 10, 22 | none | 0.125 |
| ours, `m3_dinov2_fp32_s0` | 30 | 26 = 0.87 [0.70, 0.95] | 23 = 0.77 [0.59, 0.88] | 6, 13, 25 | none | 0.25 |
| ours, small DINOv2 (`m5_dinov2_bf16_n2048`) | 10 | 6 = 0.60 [0.31, 0.83] | 4 = 0.40 [0.17, 0.69] | 6, 8 | none | 0.5 |
| ours, small SigLIP (`m5_siglip_bf16_n2048`) | 10 | 4 = 0.40 [0.17, 0.69] | 3 = 0.30 [0.11, 0.60] | 3, 10 | 1 | 1 |

Brackets are 95 % Wilson intervals; numbers in the "only" columns are seeds. The LENIENT runs of the fp32 model and the two small models are
from the 16 GB card, everything else from the 12 GB card.

- The early stop changes nothing for the published weights. It adds four successes for our bf16 predictor
  and three for the fp32 one.
- Under STRICT our bf16 predictor solves four episodes fewer than the published weights and none more (paired exact McNemar
  p = 0.125). Under LENIENT the two are the same on every episode. The fp32 predictor solves five fewer and none more
  (p = 0.0625); under LENIENT two fewer (p = 0.5).
- Episodes solved after round 1 / 2 / 3 under STRICT: published 28 / 28 / 28, `m3_dinov2_bf16_s0` 21 / 23 / 24,
  `m3_dinov2_fp32_s0` 18 / 22 / 23.

![Which CEM steps had a working plan](results/protocol_gap/plans_by_step.png)

Per episode: `results/protocol_gap/episodes.csv`. All tables: `results/protocol_gap/summary.md`.

## 2. Predictors we trained ourselves (October 2026, 16 GB card)

DINOv2 ViT-S/14 is run once over the dataset. Upstream's predictor is then trained from the cached features with upstream's
model, loss, data order and optimizer settings, for 123 858 steps. That is exactly the step count stored in the published
checkpoint (2 epochs). Evaluated with upstream's `plan.py`.

| model | validation loss | LENIENT, 30 episodes | 95 % Wilson | failed seeds |
|---|---|---|---|---|
| published weights | 0.0618 | 28/30 = 0.933 | [0.79, 0.98] | 2, 9 |
| ours, bf16 (`m3_dinov2_bf16_s0`) | 0.0620 | 28/30 = 0.933 | [0.79, 0.98] | 2, 9 |
| ours, fp32 (`m3_dinov2_fp32_s0`) | 0.0623 | 26/30 = 0.867 | [0.70, 0.95] | 2, 9, 10, 14 |

- The three predictors are equally good by validation loss (same validation slices for all, fp32).
- **These are LENIENT rates.** Under STRICT, `m3_dinov2_bf16_s0` drops to 24/30 and
  `m3_dinov2_fp32_s0` to 23/30 (section 1).
- bf16 trains about three times faster than fp32 here (3.7 against 1.3 steps/s, 9.4 against 27 hours). The success rates
  do not differ detectably (2 of 30 episodes, exact McNemar p = 0.5).
- One training seed per model.

## 3. SigLIP smoke test (October 2026, 16 GB card)

The same pipeline with SigLIP-B/16 features, projected to 384 dimensions by a fixed PCA, against a DINOv2 control. Both were
trained on the first 2 048 training episodes for 20 000 steps and evaluated on seeds 1 to 10.

| model | LENIENT | STRICT |
|---|---|---|
| DINOv2, 2 048 episodes | 6/10 | 4/10 |
| SigLIP, 2 048 episodes | 4/10 | 3/10 |

This shows that the pipeline works for a second encoder. It does not show that one encoder is better: 10 episodes and
one training seed are far too few. The validation losses (0.114 for DINOv2, 1.556 for SigLIP) cannot be compared either,
because the two feature spaces are scaled differently.

## 4. Same results on two GPUs

| | RTX A4000, 16 GB | RTX 4070 Ti, 12 GB |
|---|---|---|
| `m3_dinov2_bf16_s0`, LENIENT, 30 episodes | 28/30 | 28/30, same two failures |
| distance to the goal at all 546 simulator tests of that eval | | identical to every printed digit |
| published weights, LENIENT, 30 episodes | 28/30 | 28/30, same two failures |
| distance to the goal at all 389 simulator tests of that eval | | 384 identical to every printed digit, 5 differ by at most 2e-5 |
| validation loss of three checkpoints | | same, relative difference at most 3.4e-7 |

## 5. Cost

| | RTX A4000, 16 GB | RTX 4070 Ti, 12 GB |
|---|---|---|
| one CEM step | 12.8 s | 5.7 s |
| 30 episodes LENIENT, `m3_dinov2_bf16_s0` | 1 h 44 min | 49 min |
| 30 episodes LENIENT, published weights | not recorded | 36 min |
| 30 episodes STRICT, published weights / `m3_dinov2_bf16_s0` / `m3_dinov2_fp32_s0` | not run | 98 / 131 / 142 min |
| peak memory allocated, DINOv2 / SigLIP | 7.8 / 8.1 GB | 7.8 to 8.0 / 8.2 GB |
| predictor training, bf16 / fp32 | 3.2 / 5.1 GB | not run |

## 6. Checks of the training path (October 2026)

- **Feature cache.** Stored in fp16. Against fp32 features computed the way upstream does it: relative RMS error 2.1e-4, which
  is just fp16 rounding (`scripts/verify_cache.py`). Size for the full training set: 328 GiB (18 685 episodes, 2.3 million frames).
- **Upstream's own features depend slightly on the batch size.** With PyTorch's default settings, cuDNN switches to a TF32
  convolution kernel from a batch of about 24 images on. That changes DINOv2 features by 3e-4 to 7e-4 (relative RMS). We cache
  with TF32 off.
- **Faster attention.** Training can use PyTorch's built-in attention instead of upstream's, with the same math: relative
  difference 2.1e-7 in outputs and 2.7e-7 in gradients (`scripts/test_fast_attention.py`). Evals always use upstream's own.
