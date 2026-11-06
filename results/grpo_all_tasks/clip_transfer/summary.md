# GRPO clip-coefficient (epsilon) transfer across width

Sweeps from scripts/gen_grpo_clip_sweep.py: num_iterations = 4, lr fixed at the per-width optimum of the LR sweep, epsilon on {2^-6 2^-5 2^-4 2^-2 2^0} (symmetric clip). Late eval reward = mean of the last two evals. Optimum = grid argmax [parabola vertex in log2(eps) ±1σ, binomial bootstrap over eval prompts]. Shifts are octaves relative to width 512; slope is octaves per doubling of width (0 = perfect transfer). 'range/SE' is the spread of late reward across epsilon in units of the eval standard error: below ~2 the curve is flat and the optimum is not identifiable, which is itself the transfer-friendly outcome.

## Optimum epsilon by width

| task | param | 512 | 1024 | 2048 | slope (oct/doubling) ±1σ | range/SE 512/1024/2048 |
|---|---|---|---|---|---|---|
| GSM8k-Aug | CompleteP | 2^-2 [-2.53 ± 0.52] | 2^-6 [-6.00 ± 0.54] | 2^-4 [-3.92 ± 0.50] | -0.69 [-1.29, -0.50] | 0.8 / 0.5 / 0.9 |
| GSM8k-Aug | standard parameterization | 2^-6 [-6.00 ± 0.52] | 2^-4 [-4.68 ± 0.50] | 2^-4 [-4.87 ± 0.51] | +0.57 [+0.50, +1.01] | 2.2 / 5.6 / 1.5 |
| NuminaMath-CoT | CompleteP | 2^-5 [-5.24 ± 0.38] | 2^-6 [-6.00 ± 0.48] | 2^-4 [-4.00 ± 0.38] | +0.62 [+0.26, +0.74] | 1.6 / 1.2 / 1.7 |
| NuminaMath-CoT | standard parameterization | 2^-6 [-5.84 ± 0.52] | 2^-4 [-4.08 ± 0.42] | 2^-4 [-3.94 ± 0.40] | +0.95 [+0.50, +1.12] | 1.7 / 0.9 / 1.5 |
| KodCode | CompleteP | 2^-6 [-6.00 ± 0.52] | 2^-2 [-2.41 ± 0.50] | 2^-2 [-2.03 ± 0.53] | +1.99 [+1.50, +2.19] | 5.5 / 1.4 / 1.0 |
| KodCode | standard parameterization | 2^-4 [-4.71 ± 0.48] | 2^-4 [-3.80 ± 0.51] | 2^-2 [-2.91 ± 0.33] | +0.90 [+0.50, +1.10] | 1.6 / 0.7 / 3.7 |
| WikiSQL | CompleteP | 2^-6 [-6.00 ± 0.32] | 2^-6 [-6.00 ± 0.49] | 2^-6 [-5.27 ± 0.72] | +0.36 [-0.36, +0.50] | 2.1 / 8.3 / 5.7 |
| WikiSQL | standard parameterization | 2^-6 [-6.00 ± 0.37] | 2^-6 [-6.00 ± 0.60] | 2^-6 [-6.09 ± 0.60] | -0.04 [-0.00, +0.50] | 7.2 / 9.2 / 0.9 |
| instruction following | CompleteP | 2^-2 [-2.64 ± 0.29] | 2^-4 [-4.47 ± 0.51] | 2^-6 [-5.06 ± 0.65] | -1.21 [-1.83, -1.09] | 4.7 / 8.4 / 5.3 |
| instruction following | standard parameterization | 2^-4 [-4.61 ± 0.48] | 2^-6 [-6.00 ± 0.59] | 2^-6 [-5.23 ± 0.72] | -0.31 [-1.06, -0.18] | 8.1 / 11.1 / 10.6 |

## Transfer 512 → 1024 / 2048 and the cost of the default eps = 0.2

| task | param | shift 1024 (grid [cont.]) | regret reusing 512 eps @1024 | shift 2048 (grid [cont.]) | regret reusing 512 eps @2048 | regret of eps 0.2 (512/1024/2048) | basin95 width (oct) |
|---|---|---|---|---|---|---|---|
| GSM8k-Aug | CompleteP | -4 [-3.47 (-4.05, -2.97)] | 0.5% | -2 [-1.39 (-2.58, -1.00)] | 1.0% | 0.1% / 0.6% / 0.8% | 6.0 / 6.0 / 6.0 |
| GSM8k-Aug | standard parameterization | +2 [+1.32 (+0.87, +2.00)] | 1.0% | +2 [+1.13 (+1.00, +2.03)] | 0.2% | 0.8% / 4.5% / 2.0% | 5.1 / 3.9 / 5.7 |
| NuminaMath-CoT | CompleteP | -1 [-0.76 (-1.04, +0.00)] | 6.2% | +1 [+1.24 (+0.51, +1.49)] | 17.4% | 20.4% / 13.0% / 58.4% | 1.3 / 0.8 / 0.4 |
| NuminaMath-CoT | standard parameterization | +2 [+1.76 (+0.89, +2.17)] | 2.4% | +2 [+1.90 (+1.00, +2.24)] | 19.0% | 21.0% / 48.2% / 46.7% | 1.4 / 0.6 / 0.5 |
| KodCode | CompleteP | +4 [+3.59 (+2.94, +4.10)] | 12.6% | +4 [+3.97 (+3.00, +4.38)] | 10.1% | 3.4% / 1.0% / 1.4% | 1.6 / 2.3 / 2.2 |
| KodCode | standard parameterization | +0 [+0.91 (-0.21, +1.00)] | 0.0% | +2 [+1.80 (+1.00, +2.20)] | 1.6% | 14.9% / 4.9% / 0.3% | 2.6 / 2.9 / 3.2 |
| WikiSQL | CompleteP | +0 [+0.00 (-1.00, +0.23)] | 0.0% | +0 [+0.73 (-0.72, +1.00)] | 0.0% | 1.5% / 2.6% / 3.1% | 4.1 / 5.0 / 6.0 |
| WikiSQL | standard parameterization | +0 [+0.00 (-0.79, +1.00)] | 0.0% | +0 [-0.09 (+0.00, +1.00)] | 0.0% | 4.5% / 2.4% / 0.6% | 4.3 / 5.0 / 6.0 |
| instruction following | CompleteP | -2 [-1.83 (-2.23, -1.03)] | 5.8% | -4 [-2.42 (-3.65, -2.17)] | 7.5% | 0.7% / 4.8% / 6.4% | 3.6 / 3.7 / 3.3 |
| instruction following | standard parameterization | -2 [-1.39 (-2.21, -0.97)] | 5.3% | -2 [-0.63 (-2.13, -0.35)] | 1.4% | 6.4% / 9.1% / 13.0% | 3.3 / 1.9 / 2.5 |

## Clip activity: fraction of tokens clipped on the off-policy iteration

| task | param | width | lr | 2^-7 | 2^-6 | 2^-5 | 2^-4 | 2^-3 | 2^-2 | 2^-1 | 2^0 | eps @5% clipped | eps @1% clipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GSM8k-Aug | CompleteP | 512 | 0.00006103515625 | – | 2.6% | – | 1.4% | – | 0.5% | – | 0.0% | – | 2^-3.34 |
| GSM8k-Aug | CompleteP | 1024 | 0.00006103515625 | – | 1.8% | – | 1.1% | – | 0.4% | – | 0.0% | – | 2^-3.86 |
| GSM8k-Aug | CompleteP | 2048 | 0.0001220703125 | – | 2.2% | – | 1.5% | – | 0.8% | – | 0.1% | – | 2^-2.70 |
| GSM8k-Aug | standard parameterization | 512 | 0.00006103515625 | – | 3.0% | – | 2.9% | – | 2.0% | – | 0.1% | – | 2^-1.56 |
| GSM8k-Aug | standard parameterization | 1024 | 0.00006103515625 | – | 3.2% | – | 3.3% | – | 1.9% | – | 1.7% | – | – |
| GSM8k-Aug | standard parameterization | 2048 | 0.000030517578125 | – | 2.5% | – | 1.7% | – | 0.8% | – | 0.1% | – | 2^-2.52 |
| NuminaMath-CoT | CompleteP | 512 | 0.0001220703125 | – | 4.5% | 3.5% | 2.1% | – | 0.6% | – | 0.1% | – | 2^-2.78 |
| NuminaMath-CoT | CompleteP | 1024 | 0.0001220703125 | – | 4.4% | 3.3% | 2.2% | – | 0.6% | – | 0.1% | – | 2^-2.78 |
| NuminaMath-CoT | CompleteP | 2048 | 0.000244140625 | – | 7.0% | 6.6% | 5.1% | – | 2.7% | – | 0.1% | 2^-3.95 | 2^-1.50 |
| NuminaMath-CoT | CompleteP | 2048 (lr 2^-13 (matched)) | 0.0001220703125 | – | 4.3% | 3.2% | 1.9% | – | 0.5% | – | 0.2% | – | 2^-3.10 |
| NuminaMath-CoT | standard parameterization | 512 | 0.00006103515625 | – | 4.8% | 3.5% | 2.5% | – | 0.8% | – | 0.2% | – | 2^-2.34 |
| NuminaMath-CoT | standard parameterization | 1024 | 0.00006103515625 | – | 5.2% | 4.0% | 2.4% | – | 1.9% | – | 0.5% | 2^-5.86 | 2^-1.11 |
| NuminaMath-CoT | standard parameterization | 2048 | 0.00006103515625 | – | 6.9% | 5.6% | 3.8% | – | 2.9% | – | 0.1% | 2^-4.71 | 2^-1.45 |
| KodCode | CompleteP | 512 | 0.0001220703125 | – | 18.4% | – | 19.7% | – | 11.1% | – | 0.0% | 2^-1.78 | 2^-1.33 |
| KodCode | CompleteP | 1024 | 0.0001220703125 | – | 19.9% | – | 18.8% | – | 10.4% | – | 0.0% | 2^-1.78 | 2^-1.30 |
| KodCode | CompleteP | 2048 | 0.0001220703125 | – | 16.5% | – | 16.3% | – | 8.2% | – | 0.0% | 2^-1.83 | 2^-1.26 |
| KodCode | standard parameterization | 512 | 0.0001220703125 | – | 15.9% | – | 18.8% | – | 11.4% | – | 0.0% | 2^-1.78 | 2^-1.35 |
| KodCode | standard parameterization | 1024 | 0.00006103515625 | – | 11.6% | – | 10.8% | – | 6.0% | – | 0.0% | 2^-1.94 | 2^-1.44 |
| KodCode | standard parameterization | 2048 | 0.00006103515625 | – | 12.6% | – | 18.0% | – | 15.1% | – | 0.0% | 2^-1.69 | 2^-1.24 |
| WikiSQL | CompleteP | 512 | 0.0001220703125 | – | 8.4% | – | 12.0% | – | 14.8% | – | 0.0% | 2^-1.65 | 2^-1.12 |
| WikiSQL | CompleteP | 1024 | 0.0001220703125 | – | 3.5% | – | 7.7% | – | 12.5% | – | 0.7% | 2^-5.11 | 2^-0.25 |
| WikiSQL | CompleteP | 2048 | 0.0001220703125 | – | 4.2% | – | 9.3% | – | 8.6% | – | 1.0% | 2^-5.54 | 2^-0.02 |
| WikiSQL | standard parameterization | 512 | 0.00006103515625 | – | 3.7% | – | 10.8% | – | 10.1% | – | 0.1% | 2^-5.43 | 2^-1.10 |
| WikiSQL | standard parameterization | 1024 | 0.00006103515625 | – | 2.3% | – | 2.1% | – | 3.2% | – | 0.4% | – | 2^-0.91 |
| WikiSQL | standard parameterization | 2048 | 0.000030517578125 | – | 0.8% | – | 0.6% | – | 0.4% | – | 0.0% | – | – |
| instruction following | CompleteP | 512 | 0.0001220703125 | – | 38.3% | – | 34.1% | – | 23.6% | – | 5.7% | – | – |
| instruction following | CompleteP | 1024 | 0.0001220703125 | – | 35.6% | – | 29.5% | – | 20.2% | – | 3.8% | 2^-0.34 | – |
| instruction following | CompleteP | 2048 | 0.0001220703125 | – | 30.0% | – | 25.2% | – | 13.3% | – | 2.5% | 2^-0.83 | – |
| instruction following | standard parameterization | 512 | 0.00006103515625 | – | 31.3% | – | 22.4% | – | 11.5% | – | 1.4% | 2^-1.20 | – |
| instruction following | standard parameterization | 1024 | 0.0001220703125 | – | 34.4% | – | 36.2% | – | 34.5% | – | 9.3% | – | – |
| instruction following | standard parameterization | 2048 | 0.00006103515625 | – | 29.7% | – | 25.3% | – | 21.6% | – | 4.9% | 2^-0.02 | – |

## Per-width detail

| task | param | width | healthy | best eps (reward ± SE) | worst healthy eps | range/SE | eps within 1 SE of best | reward lost ±1 oct | collapse eps |
|---|---|---|---|---|---|---|---|---|---|
| GSM8k-Aug | CompleteP | 512 | 4/4 | 2^-2 (0.354 ± 0.013) | 2^0 (0.343) | 0.8 | 2^-6 2^-4 2^-2 2^0 | 1.0% | – |
| GSM8k-Aug | CompleteP | 1024 | 4/4 | 2^-6 (0.389 ± 0.013) | 2^0 (0.382) | 0.5 | 2^-6 2^-4 2^-2 2^0 | 0.4% | – |
| GSM8k-Aug | CompleteP | 2048 | 4/4 | 2^-4 (0.388 ± 0.013) | 2^0 (0.376) | 0.9 | 2^-6 2^-4 2^-2 2^0 | 0.6% | – |
| GSM8k-Aug | standard parameterization | 512 | 4/4 | 2^-6 (0.319 ± 0.013) | 2^0 (0.291) | 2.2 | 2^-6 2^-4 2^-2 | 1.0% | – |
| GSM8k-Aug | standard parameterization | 1024 | 4/4 | 2^-4 (0.320 ± 0.013) | 2^0 (0.250) | 5.6 | 2^-6 2^-4 | 1.6% | – |
| GSM8k-Aug | standard parameterization | 2048 | 4/4 | 2^-4 (0.363 ± 0.013) | 2^0 (0.344) | 1.5 | 2^-6 2^-4 2^-2 | 0.6% | – |
| NuminaMath-CoT | CompleteP | 512 | 4/5 | 2^-5 (0.094 ± 0.013) | 2^-2 (0.074) | 1.6 | 2^-6 2^-5 | 9.6% | 2^0 |
| NuminaMath-CoT | CompleteP | 1024 | 4/5 | 2^-6 (0.108 ± 0.014) | 2^-2 (0.092) | 1.2 | 2^-6 2^-5 2^-4 | 6.2% | 2^0 |
| NuminaMath-CoT | CompleteP | 2048 | 3/5 | 2^-4 (0.098 ± 0.013) | 2^-6 (0.077) | 1.7 | 2^-4 | 26.1% | 2^-2 |
| NuminaMath-CoT | CompleteP | 2048 (lr 2^-13 (matched)) | 4/5 | 2^-5 (0.122 ± 0.015) | 2^-2 (0.107) | 1.0 | 2^-6 2^-5 2^-4 2^-2 | 1.4% | 2^0 |
| NuminaMath-CoT | standard parameterization | 512 | 4/5 | 2^-6 (0.088 ± 0.013) | 2^-2 (0.067) | 1.7 | 2^-6 2^-5 2^-4 | 1.9% | 2^0 |
| NuminaMath-CoT | standard parameterization | 1024 | 3/5 | 2^-4 (0.105 ± 0.014) | 2^-5 (0.093) | 0.9 | 2^-6 2^-5 2^-4 | 20.0% | 2^-2 |
| NuminaMath-CoT | standard parameterization | 2048 | 3/5 | 2^-4 (0.100 ± 0.013) | 2^-6 (0.081) | 1.5 | 2^-4 | 22.2% | 2^-2 |
| KodCode | CompleteP | 512 | 4/4 | 2^-6 (0.132 ± 0.015) | 2^0 (0.056) | 5.5 | 2^-6 2^-4 2^-2 | 3.0% | – |
| KodCode | CompleteP | 1024 | 4/4 | 2^-2 (0.144 ± 0.016) | 2^0 (0.123) | 1.4 | 2^-4 2^-2 | 5.1% | – |
| KodCode | CompleteP | 2048 | 4/4 | 2^-2 (0.157 ± 0.016) | 2^-6 (0.141) | 1.0 | 2^-6 2^-4 2^-2 2^0 | 4.6% | – |
| KodCode | standard parameterization | 512 | 3/4 | 2^-4 (0.130 ± 0.015) | 2^-2 (0.107) | 1.6 | 2^-6 2^-4 | 5.2% | 2^0 |
| KodCode | standard parameterization | 1024 | 3/4 | 2^-4 (0.106 ± 0.014) | 2^-6 (0.097) | 0.7 | 2^-6 2^-4 2^-2 | 3.6% | 2^0 |
| KodCode | standard parameterization | 2048 | 4/4 | 2^-2 (0.175 ± 0.017) | 2^0 (0.115) | 3.7 | 2^-6 2^-4 2^-2 | 8.9% | – |
| WikiSQL | CompleteP | 512 | 3/4 | 2^-6 (0.575 ± 0.005) | 2^-4 (0.563) | 2.1 | 2^-6 | 1.0% | 2^0 |
| WikiSQL | CompleteP | 1024 | 4/4 | 2^-6 (0.622 ± 0.005) | 2^0 (0.578) | 8.3 | 2^-6 | 0.9% | – |
| WikiSQL | CompleteP | 2048 | 4/4 | 2^-6 (0.649 ± 0.005) | 2^0 (0.620) | 5.7 | 2^-6 2^-4 | 0.2% | – |
| WikiSQL | standard parameterization | 512 | 4/4 | 2^-6 (0.594 ± 0.005) | 2^0 (0.555) | 7.2 | 2^-6 | 1.6% | – |
| WikiSQL | standard parameterization | 1024 | 4/4 | 2^-6 (0.648 ± 0.005) | 2^0 (0.600) | 9.2 | 2^-6 | 0.7% | – |
| WikiSQL | standard parameterization | 2048 | 4/4 | 2^-6 (0.687 ± 0.005) | 2^0 (0.682) | 0.9 | 2^-6 2^-4 2^-2 2^0 | 0.1% | – |
| instruction following | CompleteP | 512 | 4/4 | 2^-2 (0.548 ± 0.022) | 2^0 (0.444) | 4.7 | 2^-2 | 5.8% | – |
| instruction following | CompleteP | 1024 | 4/4 | 2^-4 (0.569 ± 0.022) | 2^0 (0.383) | 8.4 | 2^-6 2^-4 | 2.0% | – |
| instruction following | CompleteP | 2048 | 4/4 | 2^-6 (0.575 ± 0.022) | 2^0 (0.458) | 5.3 | 2^-6 2^-4 | 0.1% | – |
| instruction following | standard parameterization | 512 | 4/4 | 2^-4 (0.523 ± 0.022) | 2^0 (0.345) | 8.1 | 2^-6 2^-4 | 2.4% | – |
| instruction following | standard parameterization | 1024 | 4/4 | 2^-6 (0.586 ± 0.022) | 2^0 (0.343) | 11.1 | 2^-6 | 2.7% | – |
| instruction following | standard parameterization | 2048 | 4/4 | 2^-6 (0.588 ± 0.022) | 2^0 (0.355) | 10.6 | 2^-6 2^-4 | 0.7% | – |
