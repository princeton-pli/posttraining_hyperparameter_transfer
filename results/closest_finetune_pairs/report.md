Closest baseline / properly scaled final fine-tune checkpoints

Metric: final `eval/generation_accuracy`, minimizing the absolute gap. Pairs match width, depth, fine-tuning step count, and evaluation sample count; learning rates may differ. Only completed runs (`global_step == max_steps`) with saved final model weights and final-step evaluation are eligible. No intermediate or best-ever scores are used. Exact fractions of correct/total determine ties, broken by higher average accuracy.

Inspected 75 completed runs across the five tasks, including older pretraining lineages. Four GSM runs that mix baseline pretraining with proper scaling in fine-tuning are excluded; their saved `proper_scaling` flags do not match the pretraining arm. One interrupted older GSM run has no completed final checkpoint. The current sweep alone contains 62 completed runs.

All numbers below are percentages; gaps are percentage points.

| Task | Width / depth | Final step | Scaled LR | Baseline LR | Scaled accuracy | Baseline accuracy | Absolute gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| kodcode | 512 / 8 | 400 | 1e-3 | 1e-3 | 24.400000 | 23.600000 | 0.800000 |
| IF | 512 / 8 | 1000 | 5e-4 | 5e-4 | 38.400000 | 38.800000 | 0.400000 |
| gsm | 1024 / 8 | 5000 | 5e-4 | 5e-4 | 37.680061 | 37.528431 | 0.151630 |
| numina | 512 / 8 | 5000 | 5e-4 | 5e-4 | 5.000000 | 5.000000 | 0.000000 |
| wikisql | 512 / 8 | 1000 | 1e-3 | 1e-3 | 59.700000 | 60.100000 | 0.400000 |

GSM caveat: the closest pair above uses different pretraining lineages (scaled checkpoint-78000 versus baseline checkpoint-19301). For the current matched pretraining sweep, use width 1024 / depth 8, step 3000, scaled LR 1e-3 and baseline LR 5e-4: 464/1319 = 35.178165% versus 469/1319 = 35.557240%, a 0.379075 percentage-point gap. The other four selected pairs already come from the current sweep.

KodCode tie: width 1024 / depth 8, step 400, scaled LR 1e-3 (57/250 = 22.8%) versus baseline LR 3e-4 (59/250 = 23.6%) also has a 0.8-point gap. The table selects width 512 because its average accuracy is higher.

Exact selected checkpoint paths and metric sources:

kodcode (all):

- Scaled: [finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8/checkpoint-400](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8/checkpoint-400); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8/checkpoint-400/trainer_state.json).
- Baseline: [finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline/checkpoint-400](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline/checkpoint-400); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_KodCode-Light-RL-10K_lr1e-3_kodcode_512_depth8_baseline/checkpoint-400/trainer_state.json).

IF (all):

- Scaled: [finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8/checkpoint-1000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8/checkpoint-1000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8/checkpoint-1000/trainer_state.json).
- Baseline: [finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline/checkpoint-1000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline/checkpoint-1000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_IF_multi_constraints_upto5_SFT_lr5e-4_if_512_depth8_baseline/checkpoint-1000/trainer_state.json).

gsm (all):

- Scaled: [finetune_checkpoint-78000_GSM8k-Aug_lr5e-4_1024_depth8/checkpoint-5000](/home/ydong/posttraining/outputs/finetune_checkpoint-78000_GSM8k-Aug_lr5e-4_1024_depth8/checkpoint-5000); [trainer state](/home/ydong/posttraining/outputs/finetune_checkpoint-78000_GSM8k-Aug_lr5e-4_1024_depth8/checkpoint-5000/trainer_state.json).
- Baseline: [finetune_checkpoint-19301_GSM8k-Aug_lr5e-4_1024_depth8_baseline/checkpoint-5000](/home/ydong/posttraining/outputs/finetune_checkpoint-19301_GSM8k-Aug_lr5e-4_1024_depth8_baseline/checkpoint-5000); [trainer state](/home/ydong/posttraining/outputs/finetune_checkpoint-19301_GSM8k-Aug_lr5e-4_1024_depth8_baseline/checkpoint-5000/trainer_state.json).

numina (all):

- Scaled: [finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_NuminaMath-CoT_lr5e-4_512_depth8_5000steps_lr5e-4/checkpoint-5000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_NuminaMath-CoT_lr5e-4_512_depth8_5000steps_lr5e-4/checkpoint-5000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_NuminaMath-CoT_lr5e-4_512_depth8_5000steps_lr5e-4/checkpoint-5000/trainer_state.json).
- Baseline: [finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_NuminaMath-CoT_lr5e-4_512_depth8_baseline_5000steps_lr5e-4/checkpoint-5000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_NuminaMath-CoT_lr5e-4_512_depth8_baseline_5000steps_lr5e-4/checkpoint-5000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_NuminaMath-CoT_lr5e-4_512_depth8_baseline_5000steps_lr5e-4/checkpoint-5000/trainer_state.json).

wikisql (all):

- Scaled: [finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_wikisql_lr1e-3_512_depth8/checkpoint-1000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_wikisql_lr1e-3_512_depth8/checkpoint-1000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_512_depth8_9650steps_fineweb_lr1e-3_wikisql_lr1e-3_512_depth8/checkpoint-1000/trainer_state.json).
- Baseline: [finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_wikisql_lr1e-3_512_depth8_baseline/checkpoint-1000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_wikisql_lr1e-3_512_depth8_baseline/checkpoint-1000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_512_depth8_baseline_9650steps_fineweb_lr5e-4_wikisql_lr1e-3_512_depth8_baseline/checkpoint-1000/trainer_state.json).

gsm (current):

- Scaled: [finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3_GSM8k-Aug_lr1e-3_1024_depth8_3000steps_lr1e-3/checkpoint-3000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3_GSM8k-Aug_lr1e-3_1024_depth8_3000steps_lr1e-3/checkpoint-3000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr1e-3_1024_depth8_19301steps_fineweb_lr1e-3_GSM8k-Aug_lr1e-3_1024_depth8_3000steps_lr1e-3/checkpoint-3000/trainer_state.json).
- Baseline: [finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4_GSM8k-Aug_lr5e-4_1024_depth8_baseline/checkpoint-3000](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4_GSM8k-Aug_lr5e-4_1024_depth8_baseline/checkpoint-3000); [trainer state](/home/ydong/posttraining/outputs/finetune_pretrain_llama_lr5e-4_1024_depth8_baseline_19301steps_fineweb_lr5e-4_GSM8k-Aug_lr5e-4_1024_depth8_baseline/checkpoint-3000/trainer_state.json).

The CSV files also include closest pairs by final validation loss, the full completed-run inventory, and current-sweep accuracy matches separately for widths 512 and 1024. `current` means the matched FineWeb pretraining sweep with scaled LR 1e-3 and baseline LR 5e-4; `all` includes the older checkpoints.
