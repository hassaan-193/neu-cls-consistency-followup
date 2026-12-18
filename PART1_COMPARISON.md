# What was planned in Part 1 and what the results show

All numbers come from `results/TABLES.md`, `results/hypotheses.json` and `seed_study/result.json`.
Test set: 270 images. Main experiment: 3 seeds (42, 43, 44). Seed study: 20 further seeds (45 to 64).

## Aim
Part 1 asked whether prediction consistency under mild texture suppression improves robustness beyond
paired-view training. Its stated rule: if C does not reliably beat B, the conclusion is
"no demonstrated additional benefit under the tested setting".

## Hypotheses

| Hypothesis | Part 1 criterion | Result | Verdict |
|---|---|---|---|
| **H1** C beats B on noise macro-F1 | Difference above 0 on every seed, with the bootstrap interval | Main: C − B = −0.017 [−0.030, −0.003]; per seed +0.091, −0.126, −0.016 | **Not supported** |
| | | Seed study (20 seeds): C − B = +0.030, 95% interval [−0.012, +0.072]; C ahead on 13 of 20 seeds | **No evidence of a difference** |
| **H1** C beats A | Same rule | C − A = +0.041 [+0.030, +0.052]; per seed +0.089, −0.027, +0.060 | **Not supported** (one seed is negative) |
| **H2** Clean accuracy is kept | Whole interval above −1 percentage point | C − A = +0.000 [+0.000, +0.000]; every model scores 1.000 on clean images | **Met** |
| **H3** Better retained accuracy under texture suppression (supporting only) | Higher is better | Suppressed accuracy: A 0.396, B 0.435, C 0.435, D 0.617 | **Partly**: C above A, equal to B |
| **H4** No class loses clean recall | Drop of more than 5 points triggers checks | No class dropped for C against A or B (clean recall is 1.000 everywhere) | **Met** |

## Noise macro-F1 by condition (mean ± SD over seeds 42, 43, 44)

| A | B | C | C2 (extra) | D (AugMix) |
|---|---|---|---|---|
| 0.412 ± 0.046 | 0.469 ± 0.010 | 0.452 ± 0.099 | 0.479 ± 0.049 | 0.533 ± 0.095 |

Seed study, B against C only: B 0.427 ± 0.080, C 0.457 ± 0.082 (20 seeds).

## Part 1 plan against what was done

| Part 1 item | Done |
|---|---|
| NEU-CLS, 1,800 images, 70/15/15 stratified split, duplicates kept together | Yes (`manifests/`) |
| ResNet-50, ImageNet weights, grey image repeated to 3 channels | Yes |
| Conditions A, B, C, D | Yes |
| λ in {0.1, 0.5, 1.0}, chosen on validation data, ties go to the moderate value | Yes: λ = 0.5. All values scored 1.000 on validation, so the tie rule decided it |
| Mild bilateral filter chosen on validation data, at most 5 points recall loss per class | Yes: d = 5, σ colour = 5, σ space = 1 |
| Primary measure: macro-F1 under Gaussian and shot noise, 3 severities | Yes |
| 3 seeds, paired 95% bootstrap intervals | Yes |
| Grad-CAM, classwise recall, suppression diagnostic | Yes |

## Differences from Part 1
1. **Condition C2 was added** (clean prediction detached) to see where any effect comes from.
2. **The filter grid was widened.** All nine points of the original grid (d = 5, σ colour 25, 50, 75 and
   three σ space values) broke the 5-point recall rule on validation data. Milder values were added before
   any B or C training, without looking at test results.
3. **The seed study was added** after the main results, because three seeds disagreed with each other.
   Its rules were written first (`seed_study/PLAN.md`). It uses the same test images, so it is a second
   experiment, not an independent test.

## What is and is not established
- **Established:** all models classify the clean test images perfectly; the mild filter keeps defects
  recognisable; AugMix (D) was the most robust model in the main experiment.
- **Not established:** that the consistency loss improves robustness. The main experiment pointed slightly
  the other way and the seed study slightly in favour, and neither is clear.
- **Not tested:** other datasets, real production images, other filters, or training on fewer images.
- **Limits:** the bootstrap intervals cover test-image sampling only; noise scores remain low for every
  model, so none is ready for deployment.
