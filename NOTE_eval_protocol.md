# Does DINO-WM's early stop raise its success rate?

2026-12-27, fp32 model added 2026-12-28. Code references are to upstream commit [`0a9492f`][commit].

**Summary.** While DINO-WM's planner searches for a plan, it tries its current plan in the real simulator after every
search step. It stops as soon as every episode in the batch succeeds. With one episode per batch, it therefore keeps the
first plan that happens to work, which could raise the success rate. We ran the same models on the same PushT episodes
with this check on and off. The effect depends on the model. For the published weights the check changed nothing: 28 of
30 solved either way. For two predictors we trained ourselves, success fell without it: from 28 to 24 of 30, and from 26
to 23. The first of them looks equal to the published weights with the check on, but not with it off. With 30 episodes,
none of these gaps is statistically significant.

## What the code does

An episode gives the planner a start state and a goal image 25 simulator steps later. Planning takes up to three rounds
(we set `max_iter=3`). Each round has three parts:

1. **Search.** The cross-entropy method (CEM) takes 30 steps. Each step draws 300 candidate plans around the current mean
   plan, scores them with the learned world model, and moves the mean to the average of the best 30.
2. **Check, inside the search.** After every step, the mean plan is run in the simulator ([cem.py, lines 123–126][check]).
   If all episodes in the batch succeed, the search stops and returns that plan ([lines 131–132][stop]).
3. **Judgement.** The returned plan is run in the simulator. If the final state is close enough to the goal, the episode
   counts as solved ([mpc.py, lines 98–112][judge]). If not, the next round plans again from where this one ended.

The check changes neither the plans nor their scores. It only decides when to stop. But it uses the same simulator and
the same success test that later produce the score, and a robot outside a simulator could not try out plans this way.

## Why the batch size could change the score

The search stops early only if *all* episodes in the batch succeed at the same step.

- **One episode per batch:** any plan along the way that works ends the search. Each round has up to 30 attempts.
- **Many episodes per batch:** the more episodes, the less likely it is that all of them succeed at the same step. When
  they do not, every episode is judged on the plan of step 30. Each round has one attempt.

So `n_evals` decides by which rule an episode is scored. Upstream's PushT config sets [`n_evals: 50`][nevals]. We had
evaluated one episode at a time, because memory grows with `n_evals` and we have 12 to 16 GB.

## What we measured

Two rules, otherwise identical settings, one episode per batch:

- **LENIENT:** upstream's code as it is.
- **STRICT:** no check inside the search. Every search takes all 30 steps, and only the judgement counts. Our wrapper sets
  the CEM planner's `evaluator` to `None`; upstream's code is not edited.

| model | episodes | LENIENT | STRICT | solved only LENIENT | solved only STRICT | McNemar p |
|---|---|---|---|---|---|---|
| published weights | 30 | 28 = 0.93 [0.79, 0.98] | 28 = 0.93 [0.79, 0.98] | none | none | 1 |
| ours, `m3_dinov2_bf16_s0` | 30 | 28 = 0.93 [0.79, 0.98] | 24 = 0.80 [0.63, 0.91] | 6, 8, 10, 22 | none | 0.125 |
| ours, `m3_dinov2_fp32_s0` | 30 | 26 = 0.87 [0.70, 0.95] | 23 = 0.77 [0.59, 0.88] | 6, 13, 25 | none | 0.25 |
| ours, small DINOv2 (`m5_dinov2_bf16_n2048`) | 10 | 6 = 0.60 [0.31, 0.83] | 4 = 0.40 [0.17, 0.69] | 6, 8 | none | 0.5 |
| ours, small SigLIP (`m5_siglip_bf16_n2048`) | 10 | 4 = 0.40 [0.17, 0.69] | 3 = 0.30 [0.11, 0.60] | 3, 10 | 1 | 1 |

Brackets are 95 % Wilson intervals; the last columns list seeds. The "small" models were trained on 2 048 episodes
instead of all 18 685. The two `m3` models have the same data, seed and settings and differ only in training precision; below,
`m3` alone means the bf16 one. The LENIENT runs of `m3` fp32 and of the small models were made on an RTX A4000, everything
else on an RTX 4070 Ti.

- **The check never lowered the number solved, and for our four models it raised it,** by 1 to 4 episodes.
- **It stops early.** In solved episodes the median stop was at step 4.5 (published) and 5 (`m3`) of 30.
- **It saves time:** 36 against 98 minutes for the published weights, 49 against 131 for `m3`.
- **It ends farther from the goal** for the published weights: median final distance 36.7 against 17.3. For `m3` it was
  28.4 against 25.1. This is upstream's `state_dist`, which includes the agent's velocity; success does not.

**Where the difference comes from.** We replayed the plan of every step of the STRICT runs in the simulator, to see what
the check would have said:

![One row per episode, one cell per CEM step of the first round, blue where the plan of that step works](results/protocol_gap/plans_by_step.png)

LENIENT stops at the first blue cell of a row. STRICT is judged on the last column. With the published weights, a
working plan is sometimes lost for a few steps, but every one is back by step 24. With `m3`, three of the 24 episodes
that had a working plan end the round without one (seeds 6, 8 and 30; 30 is solved in round 3). Seeds 10 and 22 lose
theirs the same way in later rounds. In seeds 6, 8, 10 and 22 the final plan scores better in the world model than the
last working plan did, yet it fails in the simulator. Seeds 6 and 22 end as near misses (position error 22.9 and 22.1;
the limit is 20). Seed 8 is far off.

The fp32 model loses working plans more often: five of the 23 episodes that had one end the first round without it (seeds 6,
13, 19, 24 and 25). Seeds 19 and 24 are solved in round 2. The other three are not solved, because no plan in rounds 2 and 3
works. In seeds 13 and 25 only a single step of the first round had a working plan.

**How well are the two rules matched?** The check uses no random numbers, so both rules draw the same candidates. Every
distance LENIENT logged up to its first stop equals that of the STRICT plan at the same step: all 325 for the published
weights and all 475 for `m3`. For `m3` fp32, whose two runs come from different GPUs, all 670 have the same outcome and
the distances differ by at most 5.2e-5. So in round 1 an episode solved under STRICT is always solved under LENIENT, and the
direction of the gap is built in. Only its size is a finding. In later rounds the opposite is possible, because the
check starts from a slightly rounded state and can pass a plan that the judgement then fails. That explains seed 1 of
the SigLIP model.

## What this means for our own numbers

- **Published weights:** our 28/30 does not depend on the early stop.
- **Our own predictors:** their LENIENT rates are partly due to the stop. `m3` is 24/30 when judged on final plans, and
  its fp32 version 23/30.
- **"Our predictor matches the published weights" holds only under LENIENT.** Under STRICT it solves four episodes fewer
  and none more (p = 0.125). That does not prove it is worse, but we no longer claim that it is equal.
  The fp32 version solves five fewer and none more (p = 0.0625); under LENIENT it was two fewer (p = 0.5).
- **Validation loss did not show this.** It is almost the same for the published weights, `m3` and its fp32 version (0.0618,
  0.0620 and 0.0623).
- **For comparing models, STRICT is the better rule here.** LENIENT hides whether the search ends on a working plan.

## Limits

- One environment, 30 or 10 episodes, one training seed per model. The two `m3` models are not independent evidence:
  they share data, seed and episodes. For the published weights, 0 changed outcomes in 30 still
  allows a true rate of up to about 11 %.
- We compared two rules, not two batch sizes. STRICT is what the code does when the batch never passes the check as a whole,
  for example because it contains one episode that is never solved, like seeds 2 and 9 here. We did not run a batch of 50.
- We cap planning at three rounds. Upstream's PushT config has no cap ([`max_iter: null`][maxiter]).

[commit]: https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c
[check]: https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/cem.py#L123-L126
[stop]: https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/cem.py#L131-L132
[judge]: https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/planning/mpc.py#L98-L112
[nevals]: https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/conf/plan_pusht.yaml#L30
[maxiter]: https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/conf/plan_pusht.yaml#L45
