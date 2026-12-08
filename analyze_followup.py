"""
Pre-specified contrasts on Union14M-B and the position-probe summary (written before the results
were read). Reads results/followup/u14m/*.json (STRModel), ../third_party/parseq/results/u14m/*.json
(PARSeq) and results/followup/probe/*.json; writes results/followup/step2_summary.json and prints a
Markdown report.

Contrasts (seed-paired differences, mean, per-seed values, paired-t 95% CI with n-1 df):
  C1  PARSeq 2D-RoPE - learned PE
  C2  STRModel 2D-RoPE - 1D learnable PE (matched to the ViT's per-position learned table)
  C3  STRModel 2D-RoPE - 1D RoPE, and fixed-frequency 2D-RoPE - 1D RoPE
  C4  STRModel each PE - no PE
  C1 - C2 on U: difference of means with a Welch 95% CI.
U = unweighted mean of the seven Union14M-B subsets.
"""

import glob
import json
import math
import os

import numpy as np

from make_tables import t_crit

HERE = os.path.dirname(os.path.abspath(__file__))
U14M_DIR = os.path.join(HERE, "results/followup/u14m")
PARSEQ_DIR = os.path.join(HERE, "../third_party/parseq/results/u14m")
PROBE_DIR = os.path.join(HERE, "results/followup/probe")
REV1 = os.path.join(HERE, "results/rev1")
PARSEQ_REV1 = os.path.join(HERE, "../third_party/parseq/results")
SEEDS = [0, 1, 2]
SUBSETS = ["Artistic", "Contextless", "Curve", "General", "Multi-Oriented", "Multi-Words", "Salient"]
SIX = ["IIIT5K", "SVT", "IC13", "IC15", "CUTE80", "SVTP"]
PE_STEMS = {"none": "None", "1d-sinusoidal": "1D Sinusoidal", "1d-learnable": "1D Learnable",
            "2d-sinusoidal": "2D Sinusoidal", "2d-learnable": "2D Learnable", "1d-rope": "1D RoPE",
            "2d-rope-ours": "2D-RoPE (Ours)"}
OUTCOMES = ["U"] + SUBSETS + ["Avg6"]


def load(path):
    with open(path) as f:
        r = json.load(f)
    out = {k: r["u14m"][k] for k in SUBSETS}
    out["U"] = r["u14m"]["U"]
    out["Avg6"] = r["six"]["Avg"]
    out["_six"] = {k: r["six"][k] for k in SIX}
    out["_n"] = r["n"]
    return out


def family():
    m = {}
    for s in SEEDS:
        for stem in PE_STEMS:
            p = os.path.join(U14M_DIR, f"abl_pe_{stem}_s{s}.json")
            if os.path.exists(p):
                m[(stem, s)] = load(p)
        p = os.path.join(U14M_DIR, f"abl_pe_fixfreq_2d-rope-fixed_s{s}.json")
        if os.path.exists(p):
            m[("2d-rope-fixed", s)] = load(p)
        for pos in ("learned", "rope2d"):
            p = os.path.join(PARSEQ_DIR, f"parseq_{pos}_s{s}.json")
            if os.path.exists(p):
                m[(f"parseq_{pos}", s)] = load(p)
    return m


def sanity(m):
    """Largest |difference| between the re-evaluated six-benchmark accuracies and the stored ones."""
    worst = 0.0
    for (name, s), r in m.items():
        if name.startswith("parseq_"):
            with open(os.path.join(PARSEQ_REV1, f"{name}_s{s}.json")) as f:
                ref = json.load(f)["1015_2077"]
        elif name == "2d-rope-fixed":
            with open(os.path.join(REV1, f"abl_pe_fixfreq_s{s}.json")) as f:
                ref = json.load(f)["2D-RoPE fixed"]
        else:
            with open(os.path.join(REV1, f"abl_pe_s{s}.json")) as f:
                ref = json.load(f)[PE_STEMS[name]]
        worst = max(worst, max(abs(r["_six"][b] - ref[b]) for b in SIX))
    return worst


def paired(m, a, b):
    seeds = [s for s in SEEDS if (a, s) in m and (b, s) in m]
    res = {"a": a, "b": b, "seeds": seeds}
    if len(seeds) < 2:
        return res
    for o in OUTCOMES:
        d = np.array([m[(a, s)][o] - m[(b, s)][o] for s in seeds])
        se = d.std(ddof=1) / math.sqrt(len(d))
        tc = t_crit(len(d) - 1)
        res[o] = {"mean": float(d.mean()), "per_seed": d.tolist(),
                  "ci95": [float(d.mean() - tc * se), float(d.mean() + tc * se)]}
    return res


def welch(x, y):
    x, y = np.asarray(x), np.asarray(y)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = x.mean() - y.mean()
    tc = t_crit(df)
    return {"mean": float(diff), "ci95": [float(diff - tc * se), float(diff + tc * se)], "df": float(df)}


def probe_summary():
    groups = {}
    for p in sorted(glob.glob(os.path.join(PROBE_DIR, "*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        with open(p) as f:
            r = json.load(f)
        if name.startswith("abl_pe_"):
            key = "STRModel " + name[len("abl_pe_"):].rsplit("_s", 1)[0]
        elif name.startswith("parseq_"):
            key = "PARSeq " + name[len("parseq_"):].rsplit("_s", 1)[0]
        else:
            key = name
        groups.setdefault(key, []).append((r["row_r2"], r["col_r2"], r["grid"], r["dim"]))
    out = {}
    for k, v in groups.items():
        rows, cols = np.array([x[0] for x in v]), np.array([x[1] for x in v])
        out[k] = {"n": len(v), "row_r2": rows.tolist(), "col_r2": cols.tolist(),
                  "row_mean": float(rows.mean()), "col_mean": float(cols.mean()),
                  "row_sd": float(rows.std(ddof=1)) if len(v) > 1 else None,
                  "col_sd": float(cols.std(ddof=1)) if len(v) > 1 else None,
                  "grid": v[0][2], "dim": v[0][3]}
    return out


def fmt(c, o="U"):
    if o not in c:
        return "n/a"
    x = c[o]
    seeds = ", ".join(f"{v:+.2f}" for v in x["per_seed"])
    return f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] ({seeds})"


def main():
    m = family()
    summary = {"n_models": len(m), "max_abs_six_benchmark_diff_vs_stored": sanity(m) if m else None}
    contrasts = {
        "C1 PARSeq 2D-RoPE - learned": paired(m, "parseq_rope2d", "parseq_learned"),
        "C2 STRModel 2D-RoPE - 1D learnable": paired(m, "2d-rope-ours", "1d-learnable"),
        "C3 STRModel 2D-RoPE - 1D RoPE": paired(m, "2d-rope-ours", "1d-rope"),
        "C3 STRModel fixed-freq 2D-RoPE - 1D RoPE": paired(m, "2d-rope-fixed", "1d-rope"),
    }
    for stem in list(PE_STEMS)[1:] + ["2d-rope-fixed"]:
        contrasts[f"C4 STRModel {stem} - none"] = paired(m, stem, "none")
    summary["contrasts"] = contrasts
    c1, c2 = contrasts["C1 PARSeq 2D-RoPE - learned"], contrasts["C2 STRModel 2D-RoPE - 1D learnable"]
    if "U" in c1 and "U" in c2:
        summary["C1 - C2 (U, Welch)"] = welch(c1["U"]["per_seed"], c2["U"]["per_seed"])
    means = {}
    for name in sorted({k[0] for k in m}):
        vals = {o: [m[(name, s)][o] for s in SEEDS if (name, s) in m] for o in OUTCOMES}
        means[name] = {o: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                           "n": len(v)} for o, v in vals.items()}
    summary["model_means"] = means
    singles = {}
    for p in sorted(glob.glob(os.path.join(U14M_DIR, "full_*.json"))):
        r = load(p)
        singles[os.path.splitext(os.path.basename(p))[0]] = {o: r[o] for o in OUTCOMES}
    summary["full_schedule_single_runs"] = singles
    summary["probe"] = probe_summary()
    with open(os.path.join(HERE, "results/followup/step2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"models: {len(m)}; max |six-benchmark diff vs stored JSON| = "
          f"{summary['max_abs_six_benchmark_diff_vs_stored']}")
    print("\n## Contrasts on U (mean [95% CI] (per seed))\n")
    for k, c in contrasts.items():
        print(f"- {k}: {fmt(c)}   | six-benchmark Avg: {fmt(c, 'Avg6')}")
    if "C1 - C2 (U, Welch)" in summary:
        w = summary["C1 - C2 (U, Welch)"]
        print(f"- C1 - C2 (Welch): {w['mean']:+.2f} [{w['ci95'][0]:+.2f}, {w['ci95'][1]:+.2f}], df {w['df']:.1f}")
    print("\n## Per-subset differences (descriptive)\n")
    print("| contrast | " + " | ".join(SUBSETS) + " |")
    print("|---|" + "---:|" * len(SUBSETS))
    for k in list(contrasts)[:4]:
        c = contrasts[k]
        if "U" in c:
            print(f"| {k} | " + " | ".join(f"{c[o]['mean']:+.2f}" for o in SUBSETS) + " |")
    print("\n## Model means (U, mean +/- sd over seeds)\n")
    for name, v in means.items():
        sd = v["U"]["sd"]
        print(f"- {name}: U {v['U']['mean']:.2f}" + (f" +/- {sd:.2f}" if sd is not None else "")
              + f" (n={v['U']['n']}); six Avg {v['Avg6']['mean']:.2f}")
    for name, r in singles.items():
        print(f"- {name} (single run): U {r['U']:.2f}; six Avg {r['Avg6']:.2f}")
    print("\n## Position probe (held-out R^2)\n")
    for k, v in summary["probe"].items():
        sd = (f" +/- {v['row_sd']:.3f}", f" +/- {v['col_sd']:.3f}") if v["row_sd"] is not None else ("", "")
        print(f"- {k} (n={v['n']}, grid {v['grid']}, dim {v['dim']}): row {v['row_mean']:.3f}{sd[0]}, "
              f"col {v['col_mean']:.3f}{sd[1]}")


if __name__ == "__main__":
    main()
