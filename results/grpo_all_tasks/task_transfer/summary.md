# GRPO learning-rate transfer across width, by task

Late eval reward = mean of the last two evals. Optimum = parabola vertex in log2(lr) (healthy points within ±1.25 octaves of the argmax, plus the collapsed neighbour when the argmax is the last healthy lr), ±1σ from a binomial bootstrap over eval prompts. Shifts are in octaves relative to width 512; slope is octaves per doubling of width (0 = perfect transfer, −1 = SP hidden-layer theory).

## Difficulty descriptors of the SFT policy (smallest-lr run, first logging window; median over widths)

| task | param | compl. len | train reward | eval reward | zero-var groups | entropy | best reward | gain | len at best |
|---|---|---|---|---|---|---|---|---|---|
| WikiSQL | CompleteP | 17 | 0.767 | 0.584 | 0.49 | 0.09 | 0.662 | +0.071 | 16 |
| WikiSQL | baseline (SP) | 16 | 0.873 | 0.638 | 0.68 | 0.03 | 0.669 | +0.031 | 16 |
| GSM8k-Aug | CompleteP | 25 | 0.346 | 0.260 | 0.35 | 0.37 | 0.408 | +0.104 | 30 |
| GSM8k-Aug | baseline (SP) | 25 | 0.569 | 0.292 | 0.43 | 0.26 | 0.349 | +0.072 | 30 |
| KodCode | CompleteP | 94 | 0.409 | 0.126 | 0.26 | 0.42 | 0.211 | +0.077 | 64 |
| KodCode | baseline (SP) | 91 | 0.482 | 0.136 | 0.26 | 0.38 | 0.202 | +0.066 | 69 |
| Instr. following | CompleteP | 151 | 0.454 | 0.473 | 0.19 | 2.08 | 0.709 | +0.235 | 117 |
| Instr. following | baseline (SP) | 153 | 0.483 | 0.508 | 0.20 | 2.04 | 0.692 | +0.185 | 127 |
| NuminaMath | CompleteP | 448 | 0.067 | 0.076 | 0.70 | 1.06 | 0.110 | +0.040 | 282 |
| NuminaMath | baseline (SP) | 464 | 0.065 | 0.067 | 0.70 | 1.12 | 0.112 | +0.039 | 314 |

## Optimum lr by width (shared power-of-two grid argmax; continuous estimate in brackets, log2)

| task | param | 512 | 1024 | 2048 | slope (oct/doubling) ±1σ | collapse edge 512/1024/2048 |
|---|---|---|---|---|---|---|
| WikiSQL | CompleteP | 2^-13 [-13.51 ± 0.04] | 2^-13 [-13.29 ± 0.35] | 2^-13 [-13.30 ± 0.12] | +0.11 [+0.04, +0.15] | 2^-11/2^-11/none |
| WikiSQL | baseline (SP) | 2^-14 [-13.58 ± 0.32] | 2^-14 [-13.91 ± 0.36] | 2^-15 [-14.53 ± 0.39] | -0.48 [-0.86, -0.37] | 2^-11/2^-11/2^-11 |
| GSM8k-Aug | CompleteP | 2^-14 [-13.71 ± 0.32] | 2^-14 [-13.60 ± 0.35] | 2^-13 [-13.24 ± 0.33] | +0.23 [-0.01, +0.38] | 2^-11/2^-11/2^-11 |
| GSM8k-Aug | baseline (SP) | 2^-14 [-14.29 ± 0.28] | 2^-14 [-14.53 ± 0.15] | 2^-15 [-14.96 ± 0.38] | -0.34 [-0.50, -0.08] | 2^-12/2^-13/2^-12 |
| KodCode | CompleteP | 2^-13 [-13.40 ± 0.10] | 2^-13 [-13.25 ± 0.10] | 2^-12 [-12.48 ± 0.14] | +0.46 [+0.38, +0.53] | 2^-12/2^-11/2^-11 |
| KodCode | baseline (SP) | 2^-13 [-12.94 ± 0.32] | 2^-14 [-14.31 ± 0.08] | 2^-14 [-14.29 ± 0.20] | -0.68 [-0.67, -0.37] | 2^-12/2^-13/2^-12 |
| Instr. following | CompleteP | 2^-14 [-13.56 ± 0.27] | 2^-13 [-13.10 ± 0.19] | 2^-13 [-12.75 ± 0.30] | +0.41 [+0.23, +0.56] | none/2^-11/none |
| Instr. following | baseline (SP) | 2^-14 [-13.83 ± 0.26] | 2^-13 [-13.56 ± 0.26] | 2^-14 [-13.60 ± 0.33] | +0.11 [-0.08, +0.32] | none/none/none |
| NuminaMath | CompleteP | 2^-13 [-12.97 ± 0.36] | 2^-13 [-12.71 ± 0.36] | 2^-12 [-12.47 ± 0.18] | +0.25 [+0.05, +0.37] | 2^-11/2^-11/2^-11 |
| NuminaMath | baseline (SP) | 2^-14 [-14.36 ± 0.16] | 2^-14 [-14.07 ± 0.29] | 2^-14 [-14.36 ± 0.14] | -0.00 [-0.09, +0.09] | 2^-13/2^-12/2^-13 |

## Transfer 512 → 2048

| task | param | shift (grid) | shift (parabola) ±1σ | curve-alignment shift | regret reusing 512 lr at 2048 | regret reusing 2048 lr at 512 | collapse shift | basin95 width @512 | reward lost ±1 oct (median over widths) | peak→collapse @512 |
|---|---|---|---|---|---|---|---|---|---|---|
| WikiSQL | CompleteP | +0 | +0.21 [+0.09, +0.31] | +1.25 | 0.0% | 0.0% | – | 2.34 | 6% | +2.51 |
| WikiSQL | baseline (SP) | -1 | -0.95 [-1.71, -0.74] | +0.45 | 0.0% | 2.5% | 0 | 2.96 | 8% | +2.58 |
| GSM8k-Aug | CompleteP | +1 | +0.47 [-0.01, +0.76] | +0.55 | 2.9% | 0.9% | 0 | 2.15 | 7% | +2.71 |
| GSM8k-Aug | baseline (SP) | -1 | -0.67 [-1.00, -0.17] | -0.75 | 2.3% | 2.5% | 0 | 2.03 | 8% | +2.29 |
| KodCode | CompleteP | +1 | +0.93 [+0.76, +1.07] | +0.05 | 2.3% | 99.0% | 1 | 0.55 | 49% | +1.40 |
| KodCode | baseline (SP) | -1 | -1.35 [-1.34, -0.73] | -1.20 | 42.7% | 9.4% | 0 | 0.62 | 43% | +0.94 |
| Instr. following | CompleteP | +1 | +0.81 [+0.46, +1.13] | +0.80 | 8.7% | 1.4% | – | 1.23 | 9% | – |
| Instr. following | baseline (SP) | +0 | +0.23 [-0.17, +0.64] | +0.25 | 0.0% | 0.0% | – | 1.37 | 8% | – |
| NuminaMath | CompleteP | +1 | +0.50 [+0.09, +0.74] | +0.45 | 3.0% | 15.0% | 0 | 0.63 | 16% | +1.97 |
| NuminaMath | baseline (SP) | +0 | -0.00 [-0.18, +0.18] | -0.00 | 0.0% | 0.0% | 0 | 0.36 | 57% | +1.36 |

## Spearman rho (p) between transfer metrics (rows) and difficulty descriptors (columns)

**pooled** (n = 10)

| transfer metric | compl. len | SFT eval reward | zero-var groups | entropy | best reward | gain | rel. gain |
|---|---|---|---|---|---|---|---|
| |optimum shift| (mean over widths) | -0.32 (0.37) | +0.16 (0.65) | -0.36 (0.31) | -0.16 (0.65) | +0.12 (0.75) | -0.03 (0.93) | -0.05 (0.88) |
| |optimum shift| 512→2048 | -0.33 (0.35) | +0.12 (0.75) | -0.32 (0.37) | -0.21 (0.56) | +0.04 (0.91) | -0.07 (0.85) | -0.02 (0.96) |
| |curve-alignment shift| 512→2048 | -0.54 (0.11) | +0.44 (0.20) | -0.26 (0.47) | -0.36 (0.31) | +0.28 (0.43) | +0.18 (0.63) | -0.49 (0.15) |
| max regret reusing 512 lr | +0.13 (0.73) | -0.25 (0.49) | -0.44 (0.20) | +0.29 (0.42) | -0.11 (0.76) | +0.34 (0.34) | +0.28 (0.43) |
| 95% basin width (interpolated) | -0.79 (0.01) | +0.87 (0.00) | +0.08 (0.83) | -0.67 (0.03) | +0.60 (0.07) | +0.01 (0.99) | -0.94 (0.00) |
| reward lost 1 octave off-optimum | +0.73 (0.02) | -0.73 (0.02) | +0.01 (0.99) | +0.59 (0.07) | -0.54 (0.11) | -0.22 (0.53) | +0.83 (0.00) |
| reward lost 0.5 octave off-optimum | +0.77 (0.01) | -0.83 (0.00) | -0.07 (0.85) | +0.66 (0.04) | -0.58 (0.08) | -0.02 (0.96) | +0.93 (0.00) |

**completep** (n = 5)

| transfer metric | compl. len | SFT eval reward | zero-var groups | entropy | best reward | gain | rel. gain |
|---|---|---|---|---|---|---|---|
| |optimum shift| (mean over widths) | +0.70 (0.19) | -0.30 (0.62) | -0.70 (0.19) | +0.90 (0.04) | +0.10 (0.87) | +0.50 (0.39) | +0.70 (0.19) |
| |optimum shift| 512→2048 | +0.60 (0.28) | -0.50 (0.39) | -0.60 (0.28) | +0.70 (0.19) | -0.20 (0.75) | +0.30 (0.62) | +0.90 (0.04) |
| |curve-alignment shift| 512→2048 | -0.50 (0.39) | +0.90 (0.04) | +0.00 (1.00) | -0.30 (0.62) | +0.80 (0.10) | +0.20 (0.75) | -0.90 (0.04) |
| max regret reusing 512 lr | +0.80 (0.10) | -0.30 (0.62) | -0.30 (0.62) | +0.90 (0.04) | +0.10 (0.87) | +0.40 (0.50) | +0.30 (0.62) |
| 95% basin width (interpolated) | -0.70 (0.19) | +0.80 (0.10) | +0.20 (0.75) | -0.60 (0.28) | +0.60 (0.28) | +0.10 (0.87) | -1.00 (0.00) |
| reward lost 1 octave off-optimum | +0.70 (0.19) | -0.80 (0.10) | -0.20 (0.75) | +0.60 (0.28) | -0.60 (0.28) | -0.10 (0.87) | +1.00 (0.00) |
| reward lost 0.5 octave off-optimum | +0.70 (0.19) | -0.80 (0.10) | -0.20 (0.75) | +0.60 (0.28) | -0.60 (0.28) | -0.10 (0.87) | +1.00 (0.00) |

**baseline** (n = 5)

| transfer metric | compl. len | SFT eval reward | zero-var groups | entropy | best reward | gain | rel. gain |
|---|---|---|---|---|---|---|---|
| |optimum shift| (mean over widths) | -0.70 (0.19) | +0.30 (0.62) | -0.30 (0.62) | -0.60 (0.28) | +0.10 (0.87) | -0.20 (0.75) | -0.40 (0.50) |
| |optimum shift| 512→2048 | -0.70 (0.19) | +0.30 (0.62) | -0.30 (0.62) | -0.60 (0.28) | +0.10 (0.87) | -0.20 (0.75) | -0.40 (0.50) |
| |curve-alignment shift| 512→2048 | -0.60 (0.28) | +0.10 (0.87) | -0.40 (0.50) | -0.50 (0.39) | +0.00 (1.00) | +0.10 (0.87) | -0.30 (0.62) |
| max regret reusing 512 lr | -0.30 (0.62) | +0.00 (1.00) | -0.70 (0.19) | -0.10 (0.87) | +0.10 (0.87) | +0.50 (0.39) | -0.10 (0.87) |
| 95% basin width (interpolated) | -0.90 (0.04) | +0.90 (0.04) | -0.10 (0.87) | -0.70 (0.19) | +0.70 (0.19) | -0.10 (0.87) | -1.00 (0.00) |
| reward lost 1 octave off-optimum | +0.80 (0.10) | -0.70 (0.19) | +0.20 (0.75) | +0.60 (0.28) | -0.60 (0.28) | -0.20 (0.75) | +0.90 (0.04) |
| reward lost 0.5 octave off-optimum | +0.90 (0.04) | -0.90 (0.04) | +0.10 (0.87) | +0.70 (0.19) | -0.70 (0.19) | +0.10 (0.87) | +1.00 (0.00) |

