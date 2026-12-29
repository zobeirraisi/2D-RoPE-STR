"""Additive vs rotary encoder position encodings: family contrasts and numerical checks of the propositions.

CPU only (seconds): reads stored result JSONs, runs no model.
    python analyze_encoding_families.py   ->  results/followup/encoding_families.json
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).parent / "results/followup"
FILES = {"none": "abl_pe_none", "1d-sin": "abl_pe_1d-sinusoidal", "1d-learn": "abl_pe_1d-learnable",
         "2d-sin": "abl_pe_2d-sinusoidal", "2d-learn": "abl_pe_2d-learnable", "1d-rope": "abl_pe_1d-rope",
         "2d-rope": "abl_pe_2d-rope-ours", "2d-rope-fixed": "abl_pe_fixfreq_2d-rope-fixed"}
ADD, ROT = ["1d-sin", "1d-learn", "2d-sin", "2d-learn"], ["1d-rope", "2d-rope", "2d-rope-fixed"]
SUBSETS = ["Artistic", "Contextless", "Curve", "General", "Multi-Oriented", "Multi-Words", "Salient"]


def load(metric):
    get = lambda d: d["six"]["Avg"] if metric == "Avg6" else d["u14m"][metric]
    return np.array([[get(json.loads((ROOT / f"u14m/{f}_s{s}.json").read_text())) for s in range(3)]
                     for f in FILES.values()])


def weights(a, b):
    w = np.zeros(len(FILES))
    for k in a: w[list(FILES).index(k)] += 1 / len(a)
    for k in b: w[list(FILES).index(k)] -= 1 / len(b)
    return w


CON = {"rotary - additive": (ROT, ADD), "rotary - none": (ROT, ["none"]), "additive - none": (ADD, ["none"]),
       "2D rotary - 1D rotary": (ROT[1:], ROT[:1]), "2D additive - 1D additive": (ADD[2:], ADD[:2])}


def analyze(metric):
    y = load(metric); k, n = y.shape; out = {}
    res = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + y.mean()
    df = (k - 1) * (n - 1); s2 = (res ** 2).sum() / df          # encoding + seed-block model
    for name, (a, b) in CON.items():
        w = weights(a, b); est = w @ y.mean(1)
        per_seed = w @ y; sp = per_seed.std(ddof=1) / np.sqrt(n)
        sb = np.sqrt(s2 * (w ** 2).sum() / n)
        out[name] = {"est": est, "per_seed": per_seed.tolist(),
                     "paired_ci95": (est + np.array([-1, 1]) * stats.t.ppf(.975, n - 1) * sp).tolist(),
                     "paired_p": 2 * stats.t.sf(abs(est / sp), n - 1),
                     "block_ci95": (est + np.array([-1, 1]) * stats.t.ppf(.975, df) * sb).tolist(),
                     "block_p": 2 * stats.t.sf(abs(est / sb), df)}
    out["means"] = dict(zip(FILES, y.mean(1).tolist())); out["block_df"] = df
    out["min_rotary_minus_max_other_per_seed"] = (y[5:].min(0) - y[:5].max(0)).tolist()
    return out


def raster(H, W):
    disp = list(product(range(-(H - 1), H), range(-(W - 1), W))); groups = {}
    for dh, dw in disp: groups.setdefault(W * dh + dw, []).append((dh, dw))
    multi = [g for g in groups.values() if len(g) > 1]
    cnt = lambda d: (H - abs(d[0])) * (W - abs(d[1]))            # ordered token pairs with this displacement
    return {"displacements": len(disp), "raster_offsets": len(groups), "max_multiplicity": max(map(len, groups.values())),
            "all_collisions_of_form_(1,-W)": all(sorted(g)[1][0] - sorted(g)[0][0] == 1 and
                                                 sorted(g)[0][1] - sorted(g)[1][1] == W for g in multi),
            "min_over_collisions_of_max_|dw|": min(max(abs(x[1]) for x in g) for g in multi),
            "share_token_pairs_|dw|<W/2": sum(cnt(d) for d in disp if abs(d[1]) < W / 2) / (H * W) ** 2,
            "unshared_displacements": sum(len(g) == 1 for g in groups.values()),
            "share_token_pairs_unshared": sum(cnt(g[0]) for g in groups.values() if len(g) == 1) / (H * W) ** 2}


def rot(ang, x):
    c = (x[..., ::2] + 1j * x[..., 1::2]) * np.exp(1j * ang)
    return np.stack([c.real, c.imag], -1).reshape(x.shape)


def checks():
    r = np.random.default_rng(0); H, W, D, d = 4, 16, 96, 64; N = H * W
    h, w = np.divmod(np.arange(N), W); th = 10000 ** (-np.arange(0, d, 2) / d)
    # Prop. 1: position code decodable from features f -> additive encoding absorbed by the projection
    f = r.normal(size=(N, D)); f[:, :N] = np.eye(N) + 0 * f[:, :N]; T = r.normal(size=(N, d)); P = r.normal(size=(D, d))
    B = np.zeros((D, d)); B[:N] = T
    e1 = abs(f @ P + T - f @ (P + B)).max()
    # Prop. 3: raster 1D RoPE = mixed-axis 2D RoPE with frequencies (W theta, theta)
    q, k = r.normal(size=(2, N, d)); n = np.arange(N)[:, None]
    s1 = rot(n * th, q) @ rot(n * th, k).T; a2 = h[:, None] * (W * th) + w[:, None] * th
    e3 = abs(s1 - rot(a2, q) @ rot(a2, k).T).max()
    # Prop. 2: content second difference of the rotary score varies with the displacement
    WQ, WK = r.normal(size=(2, d, d)); dq, dk = r.normal(size=(2, d))
    sd = np.array([(WQ @ dq) @ rot(x * th, WK @ dk) for x in range(N)])
    return {"prop1_max_abs_diff": e1, "prop3_max_abs_diff": e3, "prop2_second_difference_range": float(np.ptp(sd))}


out = {"U": analyze("U"), "Avg6": analyze("Avg6"), "subsets": {s: analyze(s) for s in SUBSETS},
       "raster": {"4x16": raster(4, 16), "8x32": raster(8, 32)}, "checks": checks()}
(ROOT / "encoding_families.json").write_text(json.dumps(out, indent=1, default=float))
for m in ("U", "Avg6"):
    print(m, "rotary min - other max per seed", np.round(out[m]["min_rotary_minus_max_other_per_seed"], 2))
    for c in CON:
        x = out[m][c]; print(f"  {c:28s}{x['est']:+.2f} paired {np.round(x['paired_ci95'],2)} p={x['paired_p']:.4f} | block {np.round(x['block_ci95'],2)} p={x['block_p']:.2g} seeds {np.round(x['per_seed'],2)}")
for s in SUBSETS:
    x = out["subsets"][s]; print(s, *(f"{c}: {x[c]['est']:+.2f} {np.round(x[c]['block_ci95'],2)}" for c in list(CON)[:3]))
print(json.dumps(out["raster"], indent=0), out["checks"])
