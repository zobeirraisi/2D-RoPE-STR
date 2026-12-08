"""
Linear position probe: how much (row, column) position can be read from the tokens that enter the
Transformer encoder before any positional encoding is applied?

Tokens: STRModel = output of ``cnn_proj`` (before the additive PE; RoPE models add none);
reference = ImageNet-initialized ResNet-50 backbone, 2048-d output reduced by PCA (fitted on the
probe-training half) to 512 dims. PARSeq tokens are extracted by
third_party/parseq/position_probe_parseq.py, which reuses the functions below.

Images: every image of the six benchmarks (IC13-1015/IC15-2077), read in a fixed order, split 50/50
by image with random seed 0 (the same split for every model). Targets: normalized row r/(H-1) and
column c/(W-1). Probe: ridge regression on standardized features, lambda from 1e-2..1e4 by 5-fold
cross-validation grouped by image on the training half; held-out R^2 is reported.

Usage:
    python position_probe.py --checkpoints checkpoints_rev1/abl_pe_none_s0.pt ... --imagenet_ref \
        --eval_root data_lmdb_release/evaluation --out_dir results/followup/probe
"""

import argparse
import io
import json
import os

import lmdb
import numpy as np
import torch
from PIL import Image

BENCH_DIRS = ["IIIT5k_3000", "SVT", "IC13_1015", "IC15_2077", "CUTE80", "SVTP"]
LAMBDAS = [10.0 ** k for k in range(-2, 5)]
N_FOLDS = 5


def read_images(eval_root, bench_dirs=BENCH_DIRS):
    """All images of the benchmarks as RGB PIL images, in a fixed order (benchmark, LMDB index)."""
    images = []
    for d in bench_dirs:
        env = lmdb.open(os.path.join(eval_root, d), readonly=True, lock=False, readahead=False)
        with env.begin() as txn:
            n = int(txn.get(b"num-samples"))
            for i in range(1, n + 1):
                buf = txn.get(f"image-{i:09d}".encode())
                images.append(Image.open(io.BytesIO(buf)).convert("RGB"))
        env.close()
    return images


def split(n_images, seed=0):
    perm = np.random.default_rng(seed).permutation(n_images)
    return np.sort(perm[: n_images // 2]), np.sort(perm[n_images // 2:])


@torch.no_grad()
def extract(images, transform, token_fn, batch_size=256, device="cuda"):
    """token_fn(batch) -> (B, H, W, D) tokens; returns a float32 CPU tensor (N, H, W, D)."""
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.stack([transform(im) for im in images[i:i + batch_size]]).to(device)
        out.append(token_fn(x).float().cpu())
    return torch.cat(out)


def pca_reduce(tokens, train_idx, k):
    """Project (N, H, W, C) tokens on the top-k principal axes of the training-half tokens."""
    X = tokens[train_idx].reshape(-1, tokens.shape[-1]).double()
    mu = X.mean(0)
    cov = (X - mu).T @ (X - mu) / (X.shape[0] - 1)
    _, vecs = torch.linalg.eigh(cov)
    P = vecs[:, -k:].flip(1).float()
    del X, cov
    return (tokens - mu.float()) @ P


def _xy(tokens):
    """Flatten (n, H, W, D) tokens into features and normalized (row, col) targets."""
    n, H, W, D = tokens.shape
    r = torch.arange(H, dtype=torch.float64).view(1, H, 1).expand(n, H, W) / max(H - 1, 1)
    c = torch.arange(W, dtype=torch.float64).view(1, 1, W).expand(n, H, W) / max(W - 1, 1)
    X = tokens.reshape(-1, D).double()
    Y = torch.stack([r.reshape(-1), c.reshape(-1)], 1)
    return X, Y


def ridge_probe(tokens, train_idx, test_idx, device="cuda"):
    """Held-out R^2 (row, col) of a ridge probe with lambda chosen by grouped 5-fold CV."""
    tr, te = tokens[train_idx], tokens[test_idx]
    n_tr = tr.shape[0]
    X, Y = _xy(tr)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-8)
    X = ((X - mu) / sd).to(device)
    Y = Y.to(device)
    D = X.shape[1]
    tok_per_img = tr.shape[1] * tr.shape[2]
    fold = (torch.arange(n_tr) % N_FOLDS).repeat_interleave(tok_per_img).to(device)
    # Per-fold sufficient statistics (fold-wise centering is skipped: features are already
    # standardized on the whole training half, and an intercept column absorbs the rest).
    ones = torch.ones(X.shape[0], 1, dtype=X.dtype, device=device)
    Xa = torch.cat([X, ones], 1)
    G = [Xa[fold == f].T @ Xa[fold == f] for f in range(N_FOLDS)]
    B = [Xa[fold == f].T @ Y[fold == f] for f in range(N_FOLDS)]
    G_all, B_all = sum(G), sum(B)
    reg = torch.eye(D + 1, dtype=X.dtype, device=device)
    reg[-1, -1] = 0.0  # do not penalize the intercept
    sse = torch.zeros(len(LAMBDAS), 2, dtype=X.dtype, device=device)
    for li, lam in enumerate(LAMBDAS):
        for f in range(N_FOLDS):
            w = torch.linalg.solve(G_all - G[f] + lam * reg, B_all - B[f])
            m = fold == f
            sse[li] += ((Xa[m] @ w - Y[m]) ** 2).sum(0)
    best = sse.argmin(0)
    Xt, Yt = _xy(te)
    Xt = ((Xt - mu) / sd).to(device)
    Xt = torch.cat([Xt, torch.ones(Xt.shape[0], 1, dtype=Xt.dtype, device=device)], 1)
    Yt = Yt.to(device)
    res = {}
    for j, name in enumerate(["row", "col"]):
        lam = LAMBDAS[best[j].item()]
        w = torch.linalg.solve(G_all + lam * reg, B_all[:, j:j + 1])
        pred = (Xt @ w).squeeze(1)
        ss_res = ((Yt[:, j] - pred) ** 2).sum()
        ss_tot = ((Yt[:, j] - Yt[:, j].mean()) ** 2).sum()
        res[f"{name}_r2"] = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        res[f"{name}_lambda"] = lam
    return res


def write(out_dir, name, info):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(info, f, indent=2)
    os.replace(path + ".tmp", path)
    print(f"{name}: row R2 {info['row_r2']:.4f}  col R2 {info['col_r2']:.4f}  "
          f"grid {info['grid']}  dim {info['dim']}", flush=True)


def main():
    from dataset import build_transform
    from eval_union14m import load_model
    from model import build_backbone

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--imagenet_ref", action="store_true")
    ap.add_argument("--eval_root", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    device = "cuda"
    images = read_images(args.eval_root)
    train_idx, test_idx = split(len(images))
    print(f"{len(images)} images: {len(train_idx)} train / {len(test_idx)} test", flush=True)
    transform = build_transform(32, 128, augment=False)

    for path in args.checkpoints:
        model, _, cfg = load_model(path, torch.device(device))

        def tokens(x):
            f = model.cnn(x)                                   # (B, C, H, W)
            return model.cnn_proj(f.permute(0, 2, 3, 1))       # (B, H, W, D), before any PE

        t = extract(images, transform, tokens)
        info = ridge_probe(t, train_idx, test_idx)
        info.update(model=path, pe_type=cfg.get("pe_type"), grid=list(t.shape[1:3]), dim=t.shape[-1],
                    n_images=len(images))
        write(args.out_dir, os.path.splitext(os.path.basename(path))[0], info)
        del model, t
        torch.cuda.empty_cache()

    if args.imagenet_ref:
        cnn, _ = build_backbone(8, pretrained=True)
        cnn = cnn.to(device).eval()
        t = extract(images, transform, lambda x: cnn(x).permute(0, 2, 3, 1))
        t = pca_reduce(t, train_idx, 512)
        info = ridge_probe(t, train_idx, test_idx)
        info.update(model="ResNet-50 ImageNet (torchvision DEFAULT), PCA 2048->512", pe_type=None,
                    grid=list(t.shape[1:3]), dim=t.shape[-1], n_images=len(images))
        write(args.out_dir, "imagenet_resnet50_fs8", info)


if __name__ == "__main__":
    main()
