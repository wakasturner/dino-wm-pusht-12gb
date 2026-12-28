# LENIENT vs STRICT

Written by `scripts/compare_protocols.py`. Rules: `NOTE_eval_protocol.md`.

## Success

| model | n | LENIENT | 95 % Wilson | STRICT | 95 % Wilson | solved only under LENIENT | only under STRICT | McNemar p |
|---|---|---|---|---|---|---|---|---|
| published weights | 30 | 28/30 = 0.933 | [0.79, 0.98] | 28/30 = 0.933 | [0.79, 0.98] | none | none | 1 |
| m3_dinov2_bf16_s0 | 30 | 28/30 = 0.933 | [0.79, 0.98] | 24/30 = 0.800 | [0.63, 0.91] | 6, 8, 10, 22 | none | 0.125 |
| m3_dinov2_fp32_s0 | 30 | 26/30 = 0.867 | [0.70, 0.95] | 23/30 = 0.767 | [0.59, 0.88] | 6, 13, 25 | none | 0.25 |
| m5_dinov2_bf16_n2048 | 10 | 6/10 = 0.600 | [0.31, 0.83] | 4/10 = 0.400 | [0.17, 0.69] | 6, 8 | none | 0.5 |
| m5_siglip_bf16_n2048 | 10 | 4/10 = 0.400 | [0.17, 0.69] | 3/10 = 0.300 | [0.11, 0.60] | 3, 10 | 1 | 1 |

## Episodes solved after each MPC round

| model | rule | round 1 | round 2 | round 3 |
|---|---|---|---|---|
| published weights | LENIENT | 28/30 | 28/30 | 28/30 |
| published weights | STRICT | 28/30 | 28/30 | 28/30 |
| m3_dinov2_bf16_s0 | LENIENT | 24/30 | 26/30 | 28/30 |
| m3_dinov2_bf16_s0 | STRICT | 21/30 | 23/30 | 24/30 |
| m3_dinov2_fp32_s0 | LENIENT | 23/30 | 25/30 | 26/30 |
| m3_dinov2_fp32_s0 | STRICT | 18/30 | 22/30 | 23/30 |
| m5_dinov2_bf16_n2048 | LENIENT | 5/10 | 6/10 | 6/10 |
| m5_dinov2_bf16_n2048 | STRICT | 3/10 | 4/10 | 4/10 |
| m5_siglip_bf16_n2048 | LENIENT | 3/10 | 3/10 | 4/10 |
| m5_siglip_bf16_n2048 | STRICT | 1/10 | 2/10 | 3/10 |

## Final distance and time per episode

Distance is upstream's `state_dist`, which includes the agent's velocity; success does not.

| model | median distance LENIENT | STRICT | median seconds LENIENT | STRICT | total minutes LENIENT | STRICT |
|---|---|---|---|---|---|---|
| published weights | 36.7 | 17.3 | 38 | 175 | 36 | 98 |
| m3_dinov2_bf16_s0 | 28.4 | 25.1 | 39.5 | 174 | 49 | 131 |
| m3_dinov2_fp32_s0 | 31.5 | 23.4 | 88 | 174 | 131 | 142 |
| m5_dinov2_bf16_n2048 | 25.3 | 26.1 | 367.5 | 503 | 94 | 65 |
| m5_siglip_bf16_n2048 | 53.0 | 61.8 | 1245 | 545.5 | 150 | 82 |

## CEM step at which LENIENT stopped (solved episodes, step within the round that solved them)

| model | median | min | max | steps 1-3 | steps 4-6 | steps 7-10 | steps 11-20 | steps 21-30 | solved in round 1 / 2 / 3 |
|---|---|---|---|---|---|---|---|---|---|
| published weights | 4.5 | 1 | 19 | 9 | 15 | 2 | 2 | 0 | 28 / 0 / 0 |
| m3_dinov2_bf16_s0 | 5 | 1 | 10 | 6 | 15 | 7 | 0 | 0 | 24 / 2 / 2 |
| m3_dinov2_fp32_s0 | 6 | 3 | 18 | 4 | 10 | 7 | 5 | 0 | 23 / 2 / 1 |
| m5_dinov2_bf16_n2048 | 6.5 | 2 | 18 | 2 | 1 | 1 | 2 | 0 | 5 / 1 / 0 |
| m5_siglip_bf16_n2048 | 7 | 2 | 23 | 1 | 1 | 1 | 0 | 1 | 3 / 0 / 1 |

## Checks

**published weights**
- yes: start, goal and images identical under both rules
- yes: no STRICT success in round 1 without a LENIENT success in round 1
- yes: episodes in which LENIENT never stopped early have the same outcome after every round under STRICT
- yes: same loss and mean plan at every CEM step until LENIENT stops
- LENIENT never stopped early on seeds: 2, 9; largest distance difference between the rules on them: 0
- steps compared for the shared path: 325
- passed CEM's check but failed the judgement (LENIENT): none
- PLAN_WM_CHUNK: LENIENT 128, STRICT 128 (None = not recorded)

**m3_dinov2_bf16_s0**
- yes: start, goal and images identical under both rules
- yes: no STRICT success in round 1 without a LENIENT success in round 1
- yes: episodes in which LENIENT never stopped early have the same outcome after every round under STRICT
- not testable (no trace for LENIENT): same loss and mean plan at every CEM step until LENIENT stops
- LENIENT never stopped early on seeds: 2, 9; largest distance difference between the rules on them: 0
- steps compared for the shared path: 0
- passed CEM's check but failed the judgement (LENIENT): seed 21 round 2 step 7
- PLAN_WM_CHUNK: LENIENT None, STRICT 128 (None = not recorded)

**m3_dinov2_fp32_s0**
- yes: start, goal and images identical under both rules
- yes: no STRICT success in round 1 without a LENIENT success in round 1
- yes: episodes in which LENIENT never stopped early have the same outcome after every round under STRICT
- not testable (no trace for LENIENT): same loss and mean plan at every CEM step until LENIENT stops
- LENIENT never stopped early on seeds: 2, 9, 10, 14; largest distance difference between the rules on them: 3e-05
- steps compared for the shared path: 0
- passed CEM's check but failed the judgement (LENIENT): none
- PLAN_WM_CHUNK: LENIENT None, STRICT 128 (None = not recorded)

**m5_dinov2_bf16_n2048**
- yes: start, goal and images identical under both rules
- yes: no STRICT success in round 1 without a LENIENT success in round 1
- yes: episodes in which LENIENT never stopped early have the same outcome after every round under STRICT
- not testable (no trace for LENIENT): same loss and mean plan at every CEM step until LENIENT stops
- LENIENT never stopped early on seeds: 2, 5, 9, 10; largest distance difference between the rules on them: 0
- steps compared for the shared path: 0
- passed CEM's check but failed the judgement (LENIENT): none
- PLAN_WM_CHUNK: LENIENT None, STRICT 128 (None = not recorded)

**m5_siglip_bf16_n2048**
- yes: start, goal and images identical under both rules
- yes: no STRICT success in round 1 without a LENIENT success in round 1
- yes: episodes in which LENIENT never stopped early have the same outcome after every round under STRICT
- not testable (no trace for LENIENT): same loss and mean plan at every CEM step until LENIENT stops
- LENIENT never stopped early on seeds: 2, 4, 5, 8, 9; largest distance difference between the rules on them: 0.55574
- steps compared for the shared path: 0
- passed CEM's check but failed the judgement (LENIENT): seed 1 round 3 step 13
- PLAN_WM_CHUNK: LENIENT None, STRICT 128 (None = not recorded)

