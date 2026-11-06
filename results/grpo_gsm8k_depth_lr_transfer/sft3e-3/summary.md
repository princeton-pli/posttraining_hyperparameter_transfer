# GRPO lr transfer across depth, GSM8k-Aug, width 2048

Late eval reward = mean of the last two evals (GSM8k test, 1319 prompts, SE ≈ 0.013 at reward 0.4). Optimum = parabola vertex in log2(lr) with a binomial bootstrap (±1σ). Shifts in octaves relative to depth 8; slope in octaves per doubling of depth (0 = perfect transfer).

## Reward by GRPO lr (late eval reward; × = collapsed)

**CompleteP · SFT lr 3e-3 · 5000 steps (current)**

| depth | 2^-17 | 2^-16 | 2^-15 | 2^-14 | 2^-13 | 2^-12 | 2^-11 |
|---|---|---|---|---|---|---|---|
| 8 | 0.316 | 0.348 | 0.387 | 0.404 | 0.408 | 0.389 | 0.000× |
| 12 | 0.310 | 0.374 | 0.420 | 0.432 | 0.438 | 0.425 | 0.000× |
| 16 | 0.296 | 0.377 | 0.425 | 0.457 | 0.470 | 0.452 | 0.226 |

**Standard param. · SFT lr 5e-4 · 5000 steps**

| depth | 2^-19 | 2^-18 | 2^-17 | 2^-16 | 2^-15 | 2^-14 | 2^-13 | 2^-12 | 2^-11 |
|---|---|---|---|---|---|---|---|---|---|
| 8 |  |  | 0.343 | 0.362 | 0.372 | 0.363 | 0.202 | 0.000× | 0.000× |
| 12 | 0.342 | 0.367 | 0.395 | 0.413 | 0.422 | 0.422 | 0.228 |  |  |
| 16 | 0.314 | 0.376 | 0.417 | 0.437 | 0.446 | 0.444 | 0.197 |  |  |

**CompleteP · SFT lr 3e-4 · 3000 steps (superseded)**

| depth | 1e-06 | 2^-19 | 5e-06 | 1e-05 | 2^-16 | 2^-15 | 5e-05 | 0.0001 |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.013× | 0.028× | 0.127 | 0.145 | 0.156 | 0.173 | 0.172 | 0.034× |
| 12 | 0.011× | 0.023× | 0.140 | 0.165 | 0.171 | 0.190 | 0.199 | 0.044× |
| 16 | 0.011× | 0.092 | 0.159 | 0.182 | 0.193 | 0.208 | 0.212 | 0.104 |

**CompleteP · SFT lr 3e-3 · 3000 steps (depth 8 control)**

| depth | 2^-17 | 2^-16 | 2^-15 | 2^-14 | 2^-13 | 2^-12 | 2^-11 |
|---|---|---|---|---|---|---|---|
| 8 | 0.306 | 0.344 | 0.374 | 0.398 | 0.410 | 0.376 | 0.000× |

## Optimum, basin and starting point per depth

| chain | depth | grid best lr | peak reward | parabola optimum (log2 ±1σ) | basin95 width | lost −1 oct / +1 oct | collapse lr | SFT-start eval reward | gain | compl. len SFT→best |
|---|---|---|---|---|---|---|---|---|---|---|
| CompleteP, SFT 3e-3 | 8 | 2^-13 | 0.408 | -13.31 ± 0.38 | 2.99 | 1% / 5% | 2^-11 | 0.235 | +0.173 | 25 → 30 |
| CompleteP, SFT 3e-3 | 12 | 2^-13 | 0.438 | -13.19 ± 0.39 | 3.13 | 1% / 3% | 2^-11 | 0.180 | +0.257 | 24 → 30 |
| CompleteP, SFT 3e-3 | 16 | 2^-13 | 0.470 | -13.09 ± 0.37 | 2.36 | 3% / 4% | none | 0.237 | +0.232 | 24 → 29 |
| baseline (SP), SFT 5e-4 | 8 | 2^-15 | 0.372 | -14.96 ± 0.39 | 2.53 | 3% / 2% | 2^-12 | 0.294 | +0.077 | 24 → 29 |
| baseline (SP), SFT 5e-4 | 12 | 2^-14 | 0.422 | -14.50 ± 0.11 | 2.76 | 0% / 46% | none | 0.312 | +0.110 | 25 → 30 |
| baseline (SP), SFT 5e-4 | 16 | 2^-15 | 0.446 | -14.70 ± 0.39 | 2.74 | 2% / 0% | none | 0.276 | +0.170 | 24 → 29 |
| CompleteP, SFT 3e-4 (old) | 8 | 2^-15 | 0.173 | -14.74 ± 0.37 | 1.26 | 10% / 24% | 2^-13 | 0.013 | +0.160 | 78 → 31 |
| CompleteP, SFT 3e-4 (old) | 12 | 5e-05 | 0.199 | -14.58 ± 0.12 | 0.86 | 7% / 78% | 2^-13 | 0.013 | +0.186 | 76 → 31 |
| CompleteP, SFT 3e-4 (old) | 16 | 5e-05 | 0.212 | -14.60 ± 0.20 | 1.22 | 4% / 51% | none | 0.009 | +0.203 | 105 → 31 |
| CompleteP, SFT 3e-3, 3000 steps | 8 | 2^-13 | 0.410 | -13.24 ± 0.32 | 1.97 | 3% / 8% | 2^-11 | 0.236 | +0.174 | 25 → 30 |

## Transfer depth 8 → 12 → 16

| chain | depth | shift (grid) | shift (parabola) ±1σ | alignment shift | regret reusing depth-8 lr | regret reusing this lr at depth 8 | collapse shift | peak→collapse |
|---|---|---|---|---|---|---|---|---|
| CompleteP, SFT 3e-3 | 8 | +0 | +0.00 [+0.00, +0.00] | -0.00 | 0.0% | 0.0% | 0 | +2.31 |
| CompleteP, SFT 3e-3 | 12 | +0 | +0.12 [-0.37, +0.62] | +0.15 | 0.0% | 0.0% | 0 | +2.19 |
| CompleteP, SFT 3e-3 | 16 | +0 | +0.23 [-0.31, +0.67] | +0.30 | 0.0% | 0.0% | – | – |
| baseline (SP), SFT 5e-4 | 8 | +0 | +0.00 [+0.00, +0.00] | -0.00 | 0.0% | 0.0% | 0 | +2.96 |
| baseline (SP), SFT 5e-4 | 12 | +1 | +0.47 [+0.17, +0.72] | -0.00 | 0.2% | 2.3% | – | – |
| baseline (SP), SFT 5e-4 | 16 | +0 | +0.27 [-0.38, +0.61] | -0.10 | 0.0% | 0.0% | – | – |
| CompleteP, SFT 3e-4 (old) | 8 | +0 | +0.00 [+0.00, +0.00] | -0.00 | 0.0% | 0.0% | 0 | +1.45 |
| CompleteP, SFT 3e-4 (old) | 12 | +0 | +0.16 [-0.12, +0.53] | +0.25 | 0.0% | 0.0% | 0 | +1.30 |
| CompleteP, SFT 3e-4 (old) | 16 | +0 | +0.14 [-0.25, +0.54] | -0.10 | 0.0% | 0.0% | – | – |

| chain | slope (oct / doubling of depth) ±1σ | shift 8→16 (grid) | shift 8→16 (parabola) | max regret reusing depth-8 lr |
|---|---|---|---|---|
| CompleteP, SFT 3e-3 | +0.22 [-0.30, +0.66] | +0 | +0.23 | 0.0% |
| baseline (SP), SFT 5e-4 | +0.30 [-0.34, +0.65] | +0 | +0.27 | 0.2% |
| CompleteP, SFT 3e-4 (old) | +0.15 [-0.22, +0.56] | +0 | +0.14 | 0.0% |
