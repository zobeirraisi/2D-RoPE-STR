# Pre-registration: when does 2D position matter in STR? (follow-up to [removed])

> **About this copy.** The plan was committed to the author's private manuscript repository on 2026-12-08,
> before the first evaluation. This copy was added here on 2026-12-29, after the results were known. The text is
> unchanged, except that five phrases that do not affect the analysis are replaced by [removed]. Everything
> added after the first commit is in the two dated notes at the end. Step 3 was not run.
>
> Names: "our STRModel" and "the ResNet model" are the CNN-Transformer recognizer of the paper, "Union14M-B" is
> Union14M-Benchmark, and "the June model" is the unseeded full-schedule 2D-RoPE model (`full_2drope_best.pt`).

Written 2026-12-08, after [removed] and **before** any analysis below was run. Committed to git
before the first evaluation; the commit timestamp is the record. Changes after that go in "Amendments" at the
end, dated, with the reason, and say whether any result had been seen.

## Hypothesis

H. 2D-RoPE helps a recognizer whose encoder input carries no position information of its own (a ViT with
non-overlapping patches, PARSeq), and does not help one whose input already carries it (ResNet-50 features,
our STRModel). Mechanism: padded convolutions with large receptive fields encode absolute position in the
features (Islam et al., ICLR 2020), so any explicit encoder PE is largely redundant in the CNN model.

## What has already been seen (not confirmatory)

- Six-benchmark results (IC13-1015/IC15-2077) of every checkpoint used here, from [removed]:
  PARSeq 2D-RoPE minus learned PE, seeds 0-2: +1.16, +0.35, +0.72 (mean +0.74, 95% CI [-0.26, 1.75]);
  ResNet model, 7 encoder PEs x 3 seeds: three-seed means within 0.54 points; geometric tests: no 1D/2D gap.
- Union14M-B: only the June full-schedule 2D-RoPE model was ever evaluated ([removed], Avg 33.60). No
  checkpoint used in the contrasts below has been evaluated on Union14M-B, and no position probe has been run.

## Step 2a: Union14M-B evaluation (evaluation only, no training)

Data: the 7 Union14M-B subsets (Artistic 900, Contextless 779, Curve 2,426, General 400,000,
Multi-Oriented 1,369, Multi-Words 829, Salient 1,585 raw samples). 36-character, case-insensitive word
accuracy. Each family uses its own standard test-label filtering (PARSeq `test.py` rules; our `LmdbDataset`
rules); the evaluated n per subset is recorded. Comparisons are only made within a family.

Outcome U = unweighted mean of the 7 subset accuracies.

Checkpoints (final iteration, as in the paper):
- ViT family: PARSeq `learned` and `rope2d`, seeds 0, 1, 2 (`runs/parseq_<pos>_s<seed>/checkpoints/final.ckpt`).
- CNN family: reduced-schedule models (60k, 4x16 grid), seeds 0-2, all 7 encoder PEs
  (`abl_pe_{none,1d-sinusoidal,1d-learnable,1d-rope,2d-sinusoidal,2d-learnable,2d-rope-ours}_s<seed>.pt`) and the
  fixed-frequency 2D-RoPE (`abl_pe_fixfreq_2d-rope-fixed_s<seed>.pt`); descriptive only: full-schedule
  `full_2drope_s0`, `full_1drope_s0`, `full_1dsin_s0` and the June `checkpoints/full_2drope_best.pt`.

Contrasts (seed-paired differences in U; mean, per-seed values, paired-t 95% CI with n-1 df):
- C1 (ViT): PARSeq rope2d - learned.
- C2 (CNN, matched baseline): 2D-RoPE - 1D learnable (a per-position learned table, the same form as the ViT
  `pos_embed`).
- C3 (CNN, the paper's comparison): 2D-RoPE - 1D RoPE, and fixed-frequency 2D-RoPE - 1D RoPE.
- C4 (CNN): each PE - no PE.
- C1 - C2: difference of means with a Welch 95% CI (independent models). Descriptive at n = 3.

Predictions: C1 > 0 (point estimate); C2 and C3 CIs contain 0; C1 - C2 > 0 (point estimate).
Per-subset differences are reported for every contrast but are descriptive only (7 subsets x several
contrasts: no per-subset claims). A priori, if H holds, C1 should be larger on Curve and Multi-Oriented than on
General; this is reported as an exploratory observation, whatever its direction.

## Step 2b: position probe (evaluation only)

Question: how much (row, column) position can be read linearly from the tokens that enter the Transformer
encoder before any positional encoding is applied?

- Tokens: CNN family = `cnn_proj` output (512-d, before the additive PE; RoPE models have no additive PE);
  ViT family = PARSeq `patch_embed` output (384-d, before `pos_embed`). Reference: the ImageNet-initialized
  ResNet-50 backbone (torchvision DEFAULT weights, no STR training) with its 2048-d output reduced by PCA to
  512 dims (PCA fitted on the probe-training half).
- Models: CNN reduced-schedule `none`, `1d-learnable`, `2d-rope-ours`, seeds 0-2 (9 models) + the ImageNet
  reference; PARSeq `learned`, `rope2d`, seeds 0-2 (6 models).
- Images: the 7,672 images of the six benchmarks (IC13-1015/IC15-2077 versions), each model's own test
  transform. Split by image, 50/50, random seed 0, the same split for every model.
- Targets: normalized row r/(H-1) and column c/(W-1) of each token (H x W = 4 x 16 for the CNN models,
  8 x 16 for PARSeq).
- Probe: ridge regression on standardized features; lambda from {1e-2, 1e-1, ..., 1e4} by 5-fold CV grouped by
  image on the training half; report held-out R^2 for row and column.

Prediction: column R^2 of every trained CNN model > column R^2 of every PARSeq model; the same for rows.
Reported as mean +/- sd over the 3 seeds per group; no significance test.

## Step 3 (not yet approved; listed so its analysis is fixed now)

PARSeq seeds 3 and 4 for both variants, same config. Primary outcome of the follow-up paper: six-benchmark
Avg (IC13-1015/IC15-2077), C1 over seeds 0-4 (n = 5), paired-t 95% CI. Success = lower CI bound > 0. All five
seeds are reported, with the statement that seeds 3-4 were added after [removed]. Step-2 results are
secondary and do not change this analysis. If step 3 is not run, no claim about H is made from the primary
outcome. The 0.73-point gap between our learned-PE PARSeq (91.07) and the published PARSeq (91.80, mean of
4 runs) is investigated before any submission and reported whatever its cause.

## Amendments

**Note 1 (2026-12-08 18:33, after seeing the probe values; no Union14M-B contrast computed yet).** The six
PARSeq probes give the same held-out R^2 to four decimals (row 0.0022, column 0.0005). This is not a bug: the
`patch_embed` output is an affine map of the 96 pixel values of a 4x8x3 patch (rank <= 96 < 384), so a linear
probe on it spans the same functions as a linear probe on the raw patch, whatever the trained weights. The
PARSeq probe therefore measures the linear position information in raw non-overlapping patches; it is a
property of the architecture, not of training. Analysis and prediction unchanged. Seen so far besides the
probe: the six-benchmark re-evaluations (they match the stored JSONs) and, in the logs, a few single-model
Union14M-B subset accuracies (no differences between models looked at).
Sanity check added (not a contrast): every re-evaluated six-benchmark accuracy is compared with the stored
JSON; the largest absolute difference is reported.

**Note 2 (2026-12-29, after all results were seen; no analysis changed).** Correction of a statement under "What
has already been seen". It says that the June full-schedule 2D-RoPE model had been evaluated on Union14M-B
(Avg 33.60). The log of that evaluation names another checkpoint, `verify_grid_hard_best.pt` (2D-RoPE, 10,000
iterations on the `hard` and `challenging` training sources), which is not used in this study. No log of an
earlier Union14M-B evaluation of `full_2drope_best.pt` was found; its first logged evaluation is that of Step 2a
(U = 52.09). The other statement, that no checkpoint used in the contrasts had been evaluated on Union14M-B, is not
affected. The original text above is left unchanged.
