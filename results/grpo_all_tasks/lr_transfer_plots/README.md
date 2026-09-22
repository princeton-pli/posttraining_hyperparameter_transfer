# GRPO learning-rate transfer curves

Source: `results_wide.csv`. All 257 nonempty CSV values are plotted.

Each task and parameterization has an independent PDF, SVG, and 300-dpi PNG.
The multipage PDF contains those same 10 independent figures.

Figures use thin lines, small markers, a viridis width palette, light grids,
and powers-of-two ticks, following the transfer plots in Figures 2–3 of the
[formatting reference](https://arxiv.org/pdf/2505.01618).

## Data handling

- The source parameterization key `completep` is displayed as **properly scaled**.
- Colors identify hidden widths consistently across all figures.
- Both parameterizations of a task use identical axis limits.
- Every recorded reward is preserved, including zeros and non-power-of-two learning rates.
- Empty cells are omitted, not interpreted as zero. Lines connect measured points
  within each sweep; no smoothing, extrapolation, or fitted optimum is added.
- Instruction-following 1,000-step and 1,500-step runs remain separate curves:
  solid lines/circles versus dashed lines/open squares. Width 2048 has only
  the 1,000-step series in this CSV.
- The vertical axis shows the reward values supplied in the CSV. The exporter
  defaults to the mean of the last two evaluation rewards; the wide CSV itself
  does not encode which reward statistic was selected at export time.

## Files

[All figures, one per page (PDF)](learning_rate_transfer_all.pdf)

| Task | Parameterization | PDF | SVG | PNG |
| --- | --- | --- | --- | --- |
| GSM8k-Aug | properly scaled | [PDF](gsm8k_properly_scaled.pdf) | [SVG](gsm8k_properly_scaled.svg) | [PNG](gsm8k_properly_scaled.png) |
| GSM8k-Aug | baseline | [PDF](gsm8k_baseline.pdf) | [SVG](gsm8k_baseline.svg) | [PNG](gsm8k_baseline.png) |
| Instruction following | properly scaled | [PDF](if_properly_scaled.pdf) | [SVG](if_properly_scaled.svg) | [PNG](if_properly_scaled.png) |
| Instruction following | baseline | [PDF](if_baseline.pdf) | [SVG](if_baseline.svg) | [PNG](if_baseline.png) |
| KodCode | properly scaled | [PDF](kodcode_properly_scaled.pdf) | [SVG](kodcode_properly_scaled.svg) | [PNG](kodcode_properly_scaled.png) |
| KodCode | baseline | [PDF](kodcode_baseline.pdf) | [SVG](kodcode_baseline.svg) | [PNG](kodcode_baseline.png) |
| NuminaMath-CoT | properly scaled | [PDF](numina_properly_scaled.pdf) | [SVG](numina_properly_scaled.svg) | [PNG](numina_properly_scaled.png) |
| NuminaMath-CoT | baseline | [PDF](numina_baseline.pdf) | [SVG](numina_baseline.svg) | [PNG](numina_baseline.png) |
| WikiSQL | properly scaled | [PDF](wikisql_properly_scaled.pdf) | [SVG](wikisql_properly_scaled.svg) | [PNG](wikisql_properly_scaled.png) |
| WikiSQL | baseline | [PDF](wikisql_baseline.pdf) | [SVG](wikisql_baseline.svg) | [PNG](wikisql_baseline.png) |

## Task rewards

| Task | Reward |
| --- | --- |
| GSM8k-Aug | answer exact match |
| Instruction following | constraints satisfied |
| KodCode | unit-test pass rate |
| NuminaMath-CoT | boxed answer match |
| WikiSQL | SQL exact match |

## Reproduce

From the repository root:

```bash
python src/plot_grpo_wide_lr_transfer.py
```

Dependencies: Python and Matplotlib. Use `--input` and `--output-dir`
to select a different CSV or destination. From the extracted ZIP:

```bash
python src/plot_grpo_wide_lr_transfer.py \
  --input source/results_wide.csv --output-dir plots
```
