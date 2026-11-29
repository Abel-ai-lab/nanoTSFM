---
team: jiang-convey
description: 12 layers, wider real-window phases and locked-history CDF
members:
  - name: jiang-convey
    github: jiang-convey
ai_disclosure: Codex assisted with implementation, experiment execution and reporting. We checked the fixed evaluator and scorer, signed the run artifacts and ran the official submission checker.
---

# Wider phase sampling and locked-history forecasting

## Hypothesis and method

[Record 6](https://github.com/Abel-ai-lab/nanoTSFM/pull/54) showed that a single model benefits from phase views and augmentation of real GEP-L windows. We tested whether broader phase strides during training, fuller high-stride histories during inference, and more optimizer updates under the hour limit improve transfer to GIFT-Eval.

We use the same public GEP-L revision and source power of 0.5. Every augmentation transforms one real window. We disable time reversal to preserve the direction of the window. In 25% of windows, the phase stride is drawn from five copies each of 2 and 4 plus one copy each of 3 and 5 through 12. The table keeps emphasis on the original strides while exposing the model to the high strides the period-locked inference path can use. We chose the configuration with [the prior experiments](https://github.com/Abel-ai-lab/nanoTSFM/blob/53cb210e874fd4fdb46912844c2b64b57a51149d/docs/depth-comparison-three-seeds.md), including the public GIFT-Eval results.

The 23,350,176-parameter model uses 12 layers, 384 hidden dimensions, eight heads, 32-point patches, 512-point prediction blocks and batch size 256. We train for 74,972 updates, with 512 training-context points for the first 42,972 and 1,024 thereafter. CUDA Graph captures the loss and backward for fixed shapes. The declared inference history is 12,288 points, which lets the fixed evaluator pass 1,024 network points to each phase at stride 12. It combines piecewise-linear CDFs and inverts their mixture at the nine fixed quantiles. The single checkpoint retains the official forecast interface.

## Official 12-layer results

All runs start from random initialization at `e6dfca4a8ed9503f9413996367fe5e53d8ef8017`, after basing the branch on upstream `main`. We used one physical A100-SXM4-80GB, the unmodified official evaluator and independent scorer, and 97 fresh predictions per seed. Official held-out diagnostics use GEP-Val and GEP-Test. The mean gives equal weight to the three seeds, and the spread is the sample standard deviation.

| Configuration | GIFT relative CRPS | GIFT relative MASE | GEP-Val CRPS | GEP-Test CRPS | Mean training seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Record 6, 13M | 0.532462 ± 0.000921 | 0.783990 ± 0.001930 | 0.568102 | 0.560369 | 394.93 |
| 12 layers, official | 0.520354 ± 0.001606 | 0.760348 ± 0.002471 | 0.518405 | 0.507895 | 2640.27 |

Record 6's GIFT scores and times are from maintainer verification. Its GEP diagnostics are from the original submission.

| Seed | Relative CRPS | Relative MASE | GEP-Val CRPS | GEP-Test CRPS | Training seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.520559093 | 0.761815011 | 0.518705 | 0.507328 | 2637.84 |
| 2 | 0.521847942 | 0.761734191 | 0.519868 | 0.507817 | 2638.17 |
| 7 | 0.518656238 | 0.757495044 | 0.516641 | 0.508538 | 2644.80 |

Seed 7 resumed on the same A100 from its own step-18,743 checkpoint at the same commit after a RunPod volume quota error during the step-37,486 checkpoint write. The training time in the table matches the final checkpoint and includes its uninterrupted prefix. Counting the abandoned updates adds at most 582 s for a conservative total of 3226.80 s, within the 3,600 s budget. We retained the interrupted trace and the exact resume checkpoint with its SHA-256 in the RunPod archive.

The mean CRPS improvement on Record 6 is 0.0121. It falls short of the official record margin of 0.0133. Maintainer verification determines the leaderboard outcome.

## Same-card depth ablation from the prior experiment

The figures below come from the [previous single-card, same-commit comparison](https://github.com/Abel-ai-lab/nanoTSFM/blob/53cb210e874fd4fdb46912844c2b64b57a51149d/docs/depth-comparison-three-seeds.md). Both depths were run with the same recipe and decoder. The formal runs for this submission are listed above.

| Seed | 12L CRPS | 10L CRPS | 12L MASE | 10L MASE | 12L train s | 10L train s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.520559093 | 0.522115648 | 0.761815011 | 0.760941944 | 2639.27 | 2262.13 |
| 2 | 0.521847942 | 0.521294488 | 0.761734191 | 0.763095065 | 2638.03 | 2266.12 |
| 7 | 0.518656238 | 0.518239701 | 0.757495044 | 0.756230873 | 2637.08 | 2260.87 |
| Mean ± SD | 0.520354424 ± 0.001605665 | 0.520549946 ± 0.002042425 | 0.760348082 ± 0.002471134 | 0.760089294 ± 0.003510632 | 2638.13 | 2263.04 |

| Metric | 12 layers | 10 layers |
| --- | ---: | ---: |
| Parameters | 23,350,176 | 19,805,856 |
| Mean formal training seconds | 2638.13 | 2263.04 |
| Training peak allocation, GiB | 3.405 | 2.913 |
| Forecast-only seed-7 checkpoint, bytes | 93,443,179 | 79,260,013 |
| Peak reserved forecast memory, MiB | 142 | 120 |
| Extra allocated during forecast, bytes | 13,329,920 | 13,329,920 |

The matched memory panel uses eight fixed GEP histories at each of 48, 480, and 896 lead times. The exporter verified the values, data types and strides of the trained tensors. In the paired experiment the 10-layer model had a small positive mean CRPS gap and a slightly lower MASE. Its short-horizon CRPS improved in each seed, and the longest-horizon CRPS rose. We chose the 12-layer version for the lower mean CRPS. The comparison with Record 6 also changes training exposure, augmentation and decoding, so it does not isolate their individual score effects.

## Reproduce and attribution

Run `TORCH=cuda ./run.sh train <run> configs/wide-phase-depth12-graph-74972.json <seed>` for seeds 1, 2, and 7. For each run use `./run.sh test <run>` and `./run.sh eval <run>`, then package with `./run.sh submit`. The fixed evaluator revision is `9a014e9e8ea130ba39c100c60d5dcbab7db57ac9`.

@jiang-convey directed the comparison and submission. The phase views and basic model build on Record 6 and its authors. The disclosure above describes AI assistance.
