"""Tables 2-6 and Figs. 1 and 3 of the paper, from the stored result JSONs only (CPU, seconds).

    python make_paper_assets.py [--out DIR]   ->  DIR/tables/*_rows.tex, DIR/fig_raster.pdf, DIR/fig_families.pdf

Reads step2_summary.json (analyze_followup.py) and encoding_families.json (analyze_encoding_families.py) in
results/followup. The figure text is rendered with LaTeX, so a TeX installation is needed.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).parent / "results/followup"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=R / "paper_assets", help="output folder")
OUT = ap.parse_args().out
(OUT / "tables").mkdir(parents=True, exist_ok=True)
S = json.loads((R / "step2_summary.json").read_text())
F = json.loads((R / "encoding_families.json").read_text())
SUB = ["Artistic", "Contextless", "Curve", "General", "Multi-Oriented", "Multi-Words", "Salient"]
ENC = [("none", "none", "None", "--"), ("1d-sinusoidal", "abl_pe_1d-sinusoidal", "1D sinusoidal", "add."),
       ("1d-learnable", "abl_pe_1d-learnable", "1D learnable", "add."),
       ("2d-sinusoidal", "abl_pe_2d-sinusoidal", "2D sinusoidal", "add."),
       ("2d-learnable", "abl_pe_2d-learnable", "2D learnable", "add."),
       ("1d-rope", "abl_pe_1d-rope", "1D RoPE", "rot."), ("2d-rope-ours", "abl_pe_2d-rope-ours", "2D-RoPE, learned", "rot."),
       ("2d-rope-fixed", "abl_pe_fixfreq_2d-rope-fixed", "2D-RoPE, fixed", "rot.")]
ENC[0] = ("none", "abl_pe_none", "None", "--")
mm = S["model_means"]
f2 = lambda x: f"{x:.2f}"
pm = lambda m, s, n=2: f"{m:.{n}f}\\sd{{{s:.{n}f}}}"      # \\sd: small "+- sd", defined in the preamble of the paper

# Table 3: the eight encodings on Union14M-Benchmark and the six standard benchmarks
rows = []
best = {k: max(mm[e[0]][k]["mean"] for e in ENC) for k in SUB + ["U", "Avg6"]}
for key, _, name, fam in ENC:
    m = mm[key]; cell = lambda k: (f"\\textbf{{{m[k]['mean']:.1f}}}" if abs(m[k]['mean'] - best[k]) < 1e-9 else f"{m[k]['mean']:.1f}")
    u = pm(m["U"]["mean"], m["U"]["sd"]); a = pm(m["Avg6"]["mean"], m["Avg6"]["sd"])
    if abs(m["U"]["mean"] - best["U"]) < 1e-9: u = "\\textbf{" + u + "}"
    if abs(m["Avg6"]["mean"] - best["Avg6"]) < 1e-9: a = "\\textbf{" + a + "}"
    rows.append(f"{name} & " + " & ".join(cell(k) for k in SUB) + f" & {u} & {a} \\\\")
    if key in ("none", "2d-learnable"):
        rows += ["\\midrule", f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{'Additive' if key == 'none' else 'Rotary'}}}}} \\\\"]
(OUT / "tables/u14m_rows.tex").write_text("\n".join(rows) + "\n")

# Table 4: family contrasts, with the interval paired by seed (2 df) and the pooled one of the two-way model (14 df)
ci = lambda c: f"$[{c[0]:+.2f}, {c[1]:+.2f}]$"
cib = lambda c: ci(c) if c[0] * c[1] < 0 else f"{{\\boldmath{ci(c)}}}"      # bold: excludes zero
rows = []
for metric, title in [("U", "Union14M-Benchmark, $U$"), ("Avg6", "Six standard benchmarks, Avg")]:
    if rows: rows.append("\\midrule")
    rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
    for c in ["rotary - additive", "rotary - none", "additive - none", "2D rotary - 1D rotary", "2D additive - 1D additive"]:
        x = F[metric][c]
        rows.append(f"{c.replace(' - ', ' $-$ ')} & ${x['est']:+.2f}$ & " + " / ".join("$0.00$" if abs(v) < .005 else f"${v:+.2f}$" for v in x["per_seed"]) +
                    f" & {cib(x['paired_ci95'])} & {cib(x['block_ci95'])} \\\\")
(OUT / "tables/families_rows.tex").write_text("\n".join(rows) + "\n")

# Table 2: position probe
P = S["probe"]
order = [("STRModel none", "CNN tokens, no PE"), ("STRModel 1d-learnable", "CNN tokens, 1D learnable"),
         ("STRModel 2d-rope-ours", "CNN tokens, 2D-RoPE"), ("imagenet_resnet50_fs8", "ImageNet ResNet-50 (no STR training)$^{a}$"),
         ("PARSeq learned", "PARSeq patch tokens$^{b}$")]
rows = []
for k, name in order:
    p = P[k]; sd = lambda s: "" if s is None else f"\\sd{{{s:.3f}}}"
    rows.append(f"{name} & ${p['grid'][0]}\\times{p['grid'][1]}$ & {p['row_mean']:.3f}{sd(p['row_sd'])} & {p['col_mean']:.3f}{sd(p['col_sd'])} \\\\")
(OUT / "tables/probe_rows.tex").write_text("\n".join(rows) + "\n")

# Table 6: PARSeq with the learned table and with 2D-RoPE
c1 = S["contrasts"]["C1 PARSeq 2D-RoPE - learned"]
rows = []
for s, name in [(s, s) for s in SUB] + [("U", "Mean of the seven subsets, $U$"), ("Avg6", "Six standard benchmarks, Avg")]:
    a, b, d = mm["parseq_learned"][s], mm["parseq_rope2d"][s], c1[s]
    if s == "U": rows.append("\\midrule")
    rows.append(f"{name} & {pm(a['mean'], a['sd'])} & {pm(b['mean'], b['sd'])} & ${d['mean']:+.2f}$ & {ci(d['ci95'])} \\\\")
(OUT / "tables/parseq_u14m_rows.tex").write_text("\n".join(rows) + "\n")

# Table 5: 1D vs 2D RoPE on both grids; the 4x16 rows use the same evaluation as Table 3
SIX = ["IIIT5K", "SVT", "IC13", "IC15", "CUTE80", "SVTP"]
def six_row(name, runs):
    v = {k: np.array([r[k] for r in runs]) for k in SIX + ["Avg"]}
    return f"{name} & " + " & ".join(pm(v[k].mean(), v[k].std(ddof=1), 1) for k in SIX) + \
           f" & {pm(v['Avg'].mean(), v['Avg'].std(ddof=1))} \\\\"
u14m = lambda stem: [json.loads((R / f"u14m/{stem}_s{s}.json").read_text())["six"] for s in range(3)]
fs4 = lambda key: [json.loads((R.parent / f"rev1/abl_pe_fs4_s{s}.json").read_text())[key] for s in range(3)]
rows = ["\\multicolumn{8}{@{}l}{\\emph{$4\\times16$ grid (output stride 8)}} \\\\",
        six_row("1D RoPE~\\cite{su2024roformer}", u14m("abl_pe_1d-rope")),
        six_row("2D-RoPE, learned", u14m("abl_pe_2d-rope-ours")),
        six_row("2D-RoPE, fixed", u14m("abl_pe_fixfreq_2d-rope-fixed")), "\\midrule",
        "\\multicolumn{8}{@{}l}{\\emph{$8\\times32$ grid (output stride 4)}} \\\\",
        six_row("1D RoPE", fs4("1D RoPE")), six_row("2D-RoPE, learned", fs4("2D-RoPE (Ours)"))]
(OUT / "tables/stride4_rows.tex").write_text("\n".join(rows) + "\n")

# Full-schedule single runs on Union14M-Benchmark (values quoted in Sec. 5.2)
fs = S["full_schedule_single_runs"]
rows = [f"{n} & " + " & ".join(f"{fs[k][s]:.1f}" for s in SUB) + f" & {fs[k]['U']:.2f} & {fs[k]['Avg6']:.2f} \\\\"
        for k, n in [("full_1dsin_s0", "1D sinusoidal"), ("full_1drope_s0", "1D RoPE"), ("full_2drope_s0", "2D-RoPE, learned")]]
(OUT / "tables/full_u14m_rows.tex").write_text("\n".join(rows) + "\n")

# Fig. 3: accuracy of the eight encodings, one dot per seed
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
col = {"--": "0.45", "add.": "#2A78D6", "rot.": "#D95F02"}
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True)
for ax, (metric, title) in zip(axs, [("U", r"Union14M-Benchmark, $U$ (\%)"), ("Avg6", r"Six benchmarks, Avg (\%)")]):
    for i, (key, stem, name, fam) in enumerate(ENC):
        v = [json.loads((R / f"u14m/{stem}_s{s}.json").read_text()) for s in range(3)]
        v = [x["u14m"]["U"] if metric == "U" else x["six"]["Avg"] for x in v]
        y = len(ENC) - 1 - i
        ax.scatter(v, [y] * 3, s=9, color=col[fam], alpha=0.55, lw=0)
        ax.scatter([np.mean(v)], [y], marker="|", s=90, color=col[fam], lw=1.4)
    lo = min(mm[e[0]][metric]["mean"] for e in ENC); hi = max(mm[e[0]][metric]["mean"] for e in ENC)
    ax.set_title(title + f"; range of means {hi - lo:.2f}", fontsize=8)
    ax.set_xlim(lo - 0.9, hi + 0.9) if metric == "U" else ax.set_xlim(lo - 1.0, hi + 0.8)
    ax.grid(axis="x", lw=0.3, color="0.85"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_yticks(range(len(ENC))); axs[0].set_yticklabels([e[2] for e in ENC][::-1])
for fam, lab in [("--", "no explicit PE"), ("add.", "additive"), ("rot.", "rotary")]:
    axs[1].scatter([], [], color=col[fam], s=12, label=lab)
fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3, fontsize=8, handletextpad=0.2)
fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "fig_families.pdf"); plt.close(fig)

# Fig. 1 (raster equivalence): the 2D displacements of a 4 x 16 grid. No two displacements with |dw| < W/2 share a raster
# offset, but most of them share it with one far displacement on the adjacent row; dots mark the unshared ones.
H, W = 4, 16
offsets = [W * dh + dw for dh in range(-(H - 1), H) for dw in range(-(W - 1), W)]
fig, ax = plt.subplots(figsize=(6.9, 1.9))
for dh in range(-(H - 1), H):
    for dw in range(-(W - 1), W):
        inside = abs(dw) < W / 2
        ax.add_patch(plt.Rectangle((dw - .45, dh - .45), .9, .9, color="#2A78D6" if inside else "#D95F02",
                                   alpha=0.22 if inside else 0.16, lw=0))
        if offsets.count(W * dh + dw) == 1: ax.plot(dw, dh, "o", ms=1.8, color="0.15", mew=0)
for (h1, w1), (h2, w2) in [((0, 7), (1, -9)), ((-1, -5), (-2, 11))]:
    for h, w in ((h1, w1), (h2, w2)):
        ax.add_patch(plt.Rectangle((w - .45, h - .45), .9, .9, fill=False, lw=0.9, ec="0.1"))
    ax.annotate("", xy=(w2, h2), xytext=(w1, h1), arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.1",
                                                                  connectionstyle="arc3,rad=0.2"))
ax.text(-12.3, 2.55, r"$\Delta n=7$", fontsize=7); ax.text(12.6, -2.75, r"$\Delta n=-21$", fontsize=7)
for x in (-W / 2, W / 2): ax.axvline(x, lw=0.6, ls=":", color="0.2")
ax.text(0, 3.75, r"$|\Delta w|<W'/2$: no two displacements share the same $\Delta n$", fontsize=7, ha="center")
ax.set_xlim(-W, W); ax.set_ylim(-H + .4, H + .2); ax.set_aspect("equal")
ax.set_xlabel(r"column displacement $\Delta w$"); ax.set_ylabel(r"row displ. $\Delta h$")
ax.set_yticks(range(-(H - 1), H)); ax.set_xticks(range(-(W - 1), W, 3))
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_raster.pdf"); plt.close(fig)
print(f"written to {OUT}")
