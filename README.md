# 2D-RoPE-STR

Code and results for **"Rotary versus Additive Position Encoding in CNN-Transformer Scene Text
Recognition: Redundancy, Content-Position Interaction, and the Two-Dimensional Structure of Raster
RoPE"** (Z. Raisi, manuscript, 2026).

The paper is a controlled study of position encoding in an encoder-decoder scene text recognizer
(ResNet-50 → Transformer encoder with a pluggable position encoding → autoregressive decoder). Only
the encoder position encoding changes between compared models. The paper asks what an explicit
encoding adds when the CNN tokens already carry position, and compares additive with rotary encodings
on Union14M-Benchmark and on the six standard benchmarks.

## Main results

Eight encoder encodings, 60k iterations, 4×16 grid, seeds 0–2, mean ± sd (Table 3). *U* is the
unweighted mean of the seven Union14M-Benchmark subsets, *Avg* the unweighted mean of the six
standard benchmarks:

| Encoding | Family | U | Avg |
|---|---|---|---|
| None | – | 34.51 ± 0.16 | 86.18 ± 0.21 |
| 1D sinusoidal | additive | 34.93 ± 0.32 | 86.42 ± 0.30 |
| 1D learnable | additive | 34.62 ± 0.05 | 86.30 ± 0.35 |
| 2D sinusoidal | additive | 35.12 ± 0.25 | 86.41 ± 0.23 |
| 2D learnable | additive | 35.02 ± 0.33 | 86.10 ± 0.12 |
| 1D RoPE (raster order) | rotary | 35.40 ± 0.16 | 86.64 ± 0.13 |
| 2D-RoPE, learned scales | rotary | 35.63 ± 0.20 | 86.54 ± 0.22 |
| 2D-RoPE, fixed frequencies | rotary | 35.90 ± 0.07 | 86.58 ± 0.12 |

- Rotary minus additive encodings on *U*: +0.72 points, 95% CI [0.57, 0.87], paired by seed (Table 4).
- PARSeq with 2D-RoPE in place of its learned table: +2.47 points on *U*, 95% CI [0.37, 4.58] (Table 6).

## Results of the released checkpoint

2D-RoPE in encoder self-attention, equal row/column split (32:32 per head), learnable per-axis
frequency scales, output stride 4 (8×32 grid), standard decoder without position encoding in
cross-attention, trained 300k iterations on MJ+ST (Table 7, "2D-RoPE, unseeded").

| IIIT5K | SVT | IC13-1015 | IC15-2077 | CUTE80 | SVTP | Avg |
|---|---|---|---|---|---|---|
| 96.17 | 92.43 | 95.17 | 81.17 | 90.97 | 86.51 | 90.40 |

On IC13-857 / IC15-1811: 97.08 / 84.87 (Avg 91.34).
Word accuracy, case-insensitive 36-character set, greedy decoding; the table is the output of
`evaluate.py` on the released checkpoint.

## Installation

```bash
git clone https://github.com/zobeirraisi/2D-RoPE-STR.git
cd 2D-RoPE-STR
pip install -r requirements.txt
pip install scipy   # only for analyze_encoding_families.py
```

Tested with Python 3.12, PyTorch 2.7.1 (CUDA 11.8), on an RTX 4090 and an RTX 3090.
`make_paper_assets.py` renders its figure text with LaTeX, so it also needs a TeX installation.

## Checkpoints

The four full-schedule models of Table 7 are attached to the GitHub release
[`v1.0-ijdar-rev1`](https://github.com/zobeirraisi/2D-RoPE-STR/releases/tag/v1.0-ijdar-rev1)
(weights only, fp32, about 265 MB each; optimizer state removed, weights unchanged):

| File | Model | Avg |
|---|---|---|
| `full_2drope_best.pt` | 2D-RoPE, unseeded | 90.40 |
| `full_2drope_s0.pt` | 2D-RoPE, seed 0 | 90.38 |
| `full_1drope_s0.pt` | 1D RoPE, seed 0 | 89.73 |
| `full_1dsin_s0.pt` | 1D sinusoidal, seed 0 | 89.90 |

```bash
BASE=https://github.com/zobeirraisi/2D-RoPE-STR/releases/download/v1.0-ijdar-rev1
mkdir -p release && cd release
for f in full_2drope_best.pt full_2drope_s0.pt full_1drope_s0.pt full_1dsin_s0.pt SHA256SUMS; do
  wget $BASE/$f
done
sha256sum -c SHA256SUMS && cd ..
mkdir -p checkpoints checkpoints_rev1   # paths used by the commands below
mv release/full_2drope_best.pt checkpoints/ && mv release/full_*_s0.pt checkpoints_rev1/
```

Each file holds `model` (state dict), `config` (the training arguments, read by `evaluate.py`),
`iteration`, and `results` (the evaluation output below).

The checkpoints of the 60k-iteration runs and of the PARSeq runs are not released; their result files are
in `results/`.

## Data

DTRB LMDB release, organized as

```
data_lmdb_release/
├── training/{MJ/{train,val,test}, ST}
└── evaluation/{IIIT5k_3000, SVT, IC13_1015, IC13_857, IC15_2077, IC15_1811, CUTE80, SVTP}
```

Evaluation counts every image whose label, after lower-casing and removing characters outside
the 36-character set, is non-empty and at most 25 characters long (all images of the six
benchmarks qualify). Training samples that do not qualify are replaced by random others.

Union14M-Benchmark ([Union14M](https://github.com/Mountchicken/Union14M)) is read from a folder with
one LMDB per subset: `artistic`, `contextless`, `curve`, `general`, `multi_oriented`, `multi_words`,
`salient`.

## Full-schedule models (Table 7)

```bash
python train_2drope_str.py \
    --train_sources MJ ST --iters 300000 \
    --pe_type 2drope --learnable_freq --dim_split 0.5 \
    --feature_stride 4 --batch_size 128 --accum_steps 2 \
    --amp --seed 0 --run_name full_2drope
python evaluate.py --checkpoint checkpoints/full_2drope_best.pt --out results/full_2drope.json
```

The defaults of `train_2drope_str.py` (`--feature_stride 8`, `--batch_size 256`, no
`--learnable_freq`) are not the settings of the full schedule. The released checkpoint was trained
before seeds were fixed, so a re-run reproduces it statistically, not bit for bit.

Seeded runs of 2D-RoPE and of the 1D baselines (same recipe; the 1D models use fixed frequency bases):

```bash
python train_2drope_str.py --pe_type 2drope --learnable_freq --dim_split 0.5 --train_sources MJ ST \
    --iters 300000 --feature_stride 4 --batch_size 128 --accum_steps 2 --amp --seed 0 --run_name full_2drope_s0
python train_2drope_str.py --pe_type 1drope --train_sources MJ ST --iters 300000 \
    --feature_stride 4 --batch_size 128 --accum_steps 2 --amp --seed 0 --run_name full_1drope_s0
python train_2drope_str.py --pe_type 1d_sin --train_sources MJ ST --iters 300000 \
    --feature_stride 4 --batch_size 128 --accum_steps 2 --amp --seed 0 --run_name full_1dsin_s0
```

`bash scripts/full_schedule.sh` runs the three (resumable, final-iteration checkpoints) and evaluates them.

Evaluation output (`evaluate.py`, IC13-1015 / IC15-2077, single runs):

| Model | IIIT5K | SVT | IC13 | IC15 | CUTE80 | SVTP | Avg |
|---|---|---|---|---|---|---|---|
| 2D-RoPE, seed 0 (`full_2drope_s0`) | 96.17 | 92.89 | 94.98 | 81.13 | 90.28 | 86.82 | 90.38 |
| 1D RoPE, seed 0 (`full_1drope_s0`) | 96.20 | 92.58 | 95.07 | 81.22 | 88.19 | 85.12 | 89.73 |
| 1D sinusoidal, seed 0 (`full_1dsin_s0`) | 96.00 | 91.65 | 94.98 | 80.89 | 90.28 | 85.58 | 89.90 |

## Controlled comparisons (60k iterations, MJ+ST, seeds 0–2)

```bash
for s in 0 1 2; do
  # Tables 3 and 4: seven of the eight encodings (stride 8, 4x16 grid)
  python run_ablations.py --study pe --iters 60000 --feature_stride 8 --amp \
      --train_sources MJ ST --seed $s --save_dir checkpoints_rev1 --resume \
      --out results/rev1/abl_pe_s$s.json
  # Tables 3 to 5: the eighth encoding, 2D-RoPE with fixed frequencies
  python run_ablations.py --study pe_fixfreq --iters 60000 --feature_stride 8 --amp \
      --train_sources MJ ST --seed $s --save_dir checkpoints_rev1 --resume \
      --out results/rev1/abl_pe_fixfreq_s$s.json
  # Table 5: 1D RoPE and 2D-RoPE on the 8x32 grid (stride 4)
  python run_ablations.py --study pe_fs4 --iters 60000 --feature_stride 4 \
      --batch_size 128 --accum_steps 2 --amp --train_sources MJ ST --seed $s \
      --save_dir checkpoints_rev1 --resume --out results/rev1/abl_pe_fs4_s$s.json
  # Section 5.3: 2x2 factorial, row/column split x RoPE on cross-attention keys
  python run_ablations.py --study factorial --iters 60000 --feature_stride 8 --amp \
      --train_sources MJ ST --seed $s --save_dir checkpoints_rev1 --resume \
      --out results/rev1/abl_factorial_s$s.json
done
```

Always pass `--train_sources MJ ST` and `--seed`. `bash scripts/reduced_schedule.sh [study ...]`
runs the same loops.

## Union14M-Benchmark, position probe, and contrasts (Tables 2 to 6)

Evaluation and probe (GPU; no training):

```bash
python eval_union14m.py --eval_root data_lmdb_release/evaluation --u14m_root <Union14M-Benchmark LMDBs> \
    --out_dir results/followup/u14m --checkpoints \
    checkpoints_rev1/abl_pe_{none,1d-sinusoidal,1d-learnable,1d-rope,2d-sinusoidal,2d-learnable,2d-rope-ours,fixfreq_2d-rope-fixed}_s[0-2].pt \
    checkpoints_rev1/full_{2drope,1drope,1dsin}_s0.pt checkpoints/full_2drope_best.pt
python position_probe.py --eval_root data_lmdb_release/evaluation --out_dir results/followup/probe --imagenet_ref \
    --checkpoints checkpoints_rev1/abl_pe_{none,1d-learnable,2d-rope-ours}_s[0-2].pt
```

Statistics, tables, and figures (CPU, seconds; they read only the result files in this repository):

```bash
python analyze_followup.py            # contrasts between single encodings, probe summary
                                      #   -> results/followup/step2_summary.json
python analyze_encoding_families.py   # family contrasts (Table 4), counts of raster offsets (Section 3.4, Fig. 1),
                                      #   numerical checks of Propositions 1 to 3
                                      #   -> results/followup/encoding_families.json
python make_paper_assets.py --out paper_assets   # LaTeX rows of Tables 2 to 6, Figs. 1 and 3
```

`make_paper_assets.py` reads the two summary files, so after changing a result file, run the two
analysis scripts first.

The six-benchmark averages of Table 3 come from this evaluation (batch size 512). Under mixed
precision they can differ from the stored training-time evaluations in `results/rev1/` (batch size
256) by one image on a benchmark.

## Robustness to controlled rotation and perspective (Fig. 4)

```bash
python eval_geometric.py --data_root data_lmdb_release --out_dir results/rev1/geom \
    --checkpoints checkpoints_rev1/abl_pe_*_s[0-9].pt checkpoints_rev1/abl_factorial_*_s[0-9].pt
python eval_geometric.py --data_root data_lmdb_release --out_dir results/rev1/geom \
    --checkpoints checkpoints_rev1/full_1drope_s0.pt checkpoints_rev1/full_1dsin_s0.pt \
                  checkpoints_rev1/full_2drope_s0.pt checkpoints/full_2drope_best.pt
```

`bash scripts/diagnostics.sh` runs both, and the cross-attention diagnostic below.

## PARSeq with 2D-RoPE (Tables 2 and 6)

The experiment uses a modified copy of the official PARSeq code with a 2D-RoPE option for its ViT
encoder (`model.pos_enc=rope2d`), trained on the same MJ+ST LMDBs with the official synthetic-data
recipe on one GPU (2-step gradient accumulation, learning rate rescaled to the 2-GPU step size). The
modification is `patches/parseq_rope2d.patch`, which applies to upstream PARSeq commit `1902db0`;
`scripts/parseq_transfer.sh` has the exact training and evaluation commands:

```bash
git clone https://github.com/baudm/parseq.git ../third_party/parseq
git -C ../third_party/parseq checkout 1902db0 && git -C ../third_party/parseq apply "$PWD/patches/parseq_rope2d.patch"
bash scripts/parseq_transfer.sh rope2d:0 learned:0 rope2d:1 learned:1 rope2d:2 learned:2
```

Evaluation on Union14M-Benchmark (Table 6) and position probe (PARSeq row of Table 2), in the Python
environment of the PARSeq checkout:

```bash
for pos in rope2d learned; do for s in 0 1 2; do
  python eval_union14m_parseq.py ../third_party/parseq/runs/parseq_${pos}_s$s/checkpoints/final.ckpt \
      --data_root <data root> --out results/followup/u14m_parseq/parseq_${pos}_s$s.json
done; done
python position_probe_parseq.py ../third_party/parseq/runs/parseq_*_s[0-2]/checkpoints/final.ckpt \
    --eval_root data_lmdb_release/evaluation --out_dir results/followup/probe
```

`<data root>` needs a folder `test/` with one LMDB (or link) per test set: `IIIT5k`, `SVT`, `IC13_1015`,
`IC15_2077`, `CUTE80`, `SVTP`, and the seven Union14M-Benchmark folders listed under Data. Set
`PARSEQ_DIR` if the PARSeq checkout is not in `../third_party/parseq`.

Six standard benchmarks (IC13-1015 / IC15-2077), mean ± sd over seeds 0–2:

| Model | IIIT5K | SVT | IC13 | IC15 | CUTE80 | SVTP | Avg |
|---|---|---|---|---|---|---|---|
| PARSeq (learned PE) | 96.28 ± 0.11 | 92.84 ± 0.32 | 95.73 ± 0.15 | 82.47 ± 0.25 | 91.20 ± 0.87 | 87.91 ± 0.81 | 91.07 ± 0.25 |
| PARSeq + 2D-RoPE | 96.71 ± 0.27 | 92.89 ± 0.56 | 95.93 ± 0.50 | 83.26 ± 0.28 | 93.06 ± 0.69 | 89.04 ± 0.09 | 91.81 ± 0.19 |

## Analysis plan

[`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md) was written on 2026-12-08, before any of these models was evaluated on
Union14M-Benchmark. It fixes that evaluation, the position probe, and the contrasts C1 to C4 of
`analyze_followup.py` with their paired intervals. The family contrasts and the pooled intervals of Table 4 and
the propositions were formulated after these results were known.

## Tables and figures of the paper

Every results table is generated from the result JSONs in this repository; the rows of published methods in
Table 7 are copied from the cited papers, with table numbers.

| Paper | Command | Reads |
|---|---|---|
| Table 2 | `make_paper_assets.py` | `results/followup/probe/` |
| Table 3, Fig. 3 | `make_paper_assets.py` | `results/followup/u14m/` |
| Table 4 | `analyze_encoding_families.py`, `make_paper_assets.py` | `results/followup/u14m/` |
| Table 5 | `make_paper_assets.py` | `results/followup/u14m/` (4×16 grid), `results/rev1/abl_pe_fs4_s*.json` (8×32 grid) |
| Table 6 | `make_paper_assets.py` | `results/followup/u14m_parseq/` |
| Table 7, our rows | `make_tables.py full` | `results/rev1/full_*_s0.json`, `results/full_2drope_allsplits.json` |
| Fig. 1 | `make_paper_assets.py` | grid geometry only |
| Fig. 4 | `make_tables.py geom`, then `make_geom_figure.py --out fig_geom.pdf` | `results/rev1/geom/` |
| Section 5.3, 8×32 grid | `make_tables.py pe_fs4` | `results/rev1/abl_pe_fs4_s*.json` |
| Section 5.3, factorial | `make_tables.py factorial` | `results/rev1/abl_factorial_s*.json` |
| Section 5.4, difference between the two gains | `analyze_followup.py` | `results/followup/` |

Fig. 2 is drawn in the LaTeX source of the paper. `make_tables.py` writes to `results/rev1/tables/`.

**Numbering in script comments.** Comments in the older scripts use the numbering of an earlier version
of the manuscript. There, Table 2 is now Table 7, the multi-seed column of Table 3 is the last column
of Table 3, Table 6 is the factorial of Section 5.3, Table 7 is the last row of Table 6, and Fig. 3 is
Fig. 4; Table 5 keeps its number. Its Tables 4 and 8 and Figs. 1, 4, and 5 are not in the current paper.

## Experiments that are not in the current paper

Single-run ablations (60k iterations, stride 8, batch 256, AMP). These runs predate `--seed`, so a
re-run reproduces them statistically, not exactly. The `cross` study uses the pre-norm decoder that
supports rotated keys in all three rows:

```bash
for study in pe freq dim layers cross; do
  python run_ablations.py --study $study --iters 60000 --feature_stride 8 --amp \
      --train_sources MJ ST --out results/abl_$study.json
done
```

Per-layer decoder cross-attention diagnostic of the factorial models (`results/rev1/xattn/`):

```bash
python analyze_cross_attention.py --data_root data_lmdb_release --out_dir results/rev1/xattn \
    --checkpoints checkpoints_rev1/abl_factorial_*_s[0-9].pt
python make_tables.py xattn
```

Overview figure, disagreement analysis, and attention maps:

```bash
python make_overview_figure.py --out fig_overview.pdf
python make_qualitative.py        # disagreement counts -> results/netwins.json
                                  # (single-run 1D-sinusoidal / 2D-RoPE pair)
python make_tables.py netwins     # rows + McNemar p -> results/rev1/tables/netwins_rows.tex
python make_disagreement_figure.py --out fig_qualitative.pdf   # first disagreement in each direction on CUTE80,
                                  # SVTP, IC15 (rule fixed in advance) -> results/rev1/fig4_disagreements.json
python make_attention_sbs.py --out fig_attention_sbs.pdf --models \
    "1D sinusoidal=checkpoints_rev1/full_1dsin_s0.pt" "1D RoPE=checkpoints_rev1/full_1drope_s0.pt" \
    "2D-RoPE=checkpoints_rev1/full_2drope_s0.pt"
```

## Code structure

| File | Purpose |
|------|---------|
| `model.py` | `STRModel` and all position encodings (`none`, `1d_sin`, `1d_learn`, `2d_sin`, `2d_learn`, `1drope`, `2drope`; optional RoPE on cross-attention keys) |
| `train_2drope_str.py` | Training (AMP, cosine schedule, gradient accumulation, seeding, atomic resumable checkpoints) |
| `run_ablations.py` | Studies: `pe`, `pe_fixfreq`, `pe_fs4`, `factorial`, `dim`, `freq`, `layers`, `cross` |
| `evaluate.py` | Word accuracy on the six benchmarks, JSON output |
| `eval_union14m.py` | Word accuracy on the six benchmarks and the seven Union14M-Benchmark subsets |
| `position_probe.py` | Linear probe of row and column position in the encoder-input tokens |
| `eval_union14m_parseq.py`, `position_probe_parseq.py` | The same two evaluations for PARSeq |
| `eval_geometric.py` | Controlled rotation / perspective evaluation |
| `analyze_followup.py` | Seed-paired contrasts between encodings on Union14M-Benchmark, probe summary |
| `analyze_encoding_families.py` | Family contrasts (paired and pooled intervals), raster-offset counts, numerical checks of the propositions |
| `make_paper_assets.py` | Tables 2 to 6, Figs. 1 and 3 |
| `make_tables.py`, `make_*_figure.py` | Full-schedule, factorial, and geometric tables; Fig. 4; figures of the earlier version |
| `analyze_cross_attention.py` | Per-layer decoder cross-attention diagnostic |
| `make_qualitative.py`, `make_attention_sbs.py` | Qualitative examples, disagreement counts, attention maps |
| `dataset.py` | LMDB reader, label converter, transforms |
| `scripts/` | Resumable launchers: full schedule, reduced-schedule studies, diagnostics, PARSeq transfer |
| `patches/parseq_rope2d.patch` | 2D-RoPE option for PARSeq |
| `ANALYSIS_PLAN.md` | Analysis plan of the Union14M-Benchmark evaluation and the position probe |

## Reproducibility

- `--seed` fixes PyTorch, NumPy, Python, and DataLoader worker seeds. GPU kernels are not forced
  to be deterministic, so seeded runs are repeatable in data order and initialization, not bit
  for bit. The released checkpoint and the single-run ablations did not fix the seed.
- AdamW weight decay (0.01) applies to all parameters, including the learnable frequency scales.
- Checkpoint resumption restores optimizer and scaler state.

## License

MIT
