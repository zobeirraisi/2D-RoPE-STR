"""
Evaluate STRModel checkpoints on the six standard benchmarks (IC13-1015/IC15-2077) and on the
seven Union14M-B subsets (Jiang et al., ICCV 2023). 36-character, case-insensitive word accuracy,
same label filtering as evaluate.py. One JSON per checkpoint:

    {"six": {bench: acc, ..., "Avg": mean of six}, "u14m": {subset: acc, ..., "U": mean of seven},
     "n": {set: evaluated samples}, "checkpoint": ..., "pe_type": ...}

Existing output files are skipped, so the script can be re-run after an interruption.

Usage:
    python eval_union14m.py --checkpoints checkpoints_rev1/abl_pe_*_s0.pt \
        --eval_root data_lmdb_release/evaluation --u14m_root <Union14M-B root> --out_dir results/followup/u14m
"""

import argparse
import json
import os

import torch

from dataset import EVAL_BENCHMARKS, LabelConverter, LmdbDataset
from evaluate import evaluate_dataset
from model import STRModel

U14M_BENCHMARKS = {
    "artistic": "Artistic", "contextless": "Contextless", "curve": "Curve", "general": "General",
    "multi_oriented": "Multi-Oriented", "multi_words": "Multi-Words", "salient": "Salient",
}


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    converter = LabelConverter(max_len=cfg.get("max_len", 25))
    model = STRModel(
        vocab_size=converter.vocab_size,
        pe_type=cfg.get("pe_type", "2drope"),
        learnable_freq=cfg.get("learnable_freq", False),
        dim_split=cfg.get("dim_split", 0.5),
        feature_stride=cfg.get("feature_stride", 8),
        num_encoder_layers=cfg.get("num_encoder_layers", 6),
        num_decoder_layers=cfg.get("num_decoder_layers", 6),
        rope_base_h=cfg.get("rope_base_h", 10000.0),
        rope_base_w=cfg.get("rope_base_w", 10000.0),
        cross_pe=cfg.get("cross_pe", None),
        pretrained_backbone=False,
        max_len=converter.max_len,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), converter, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--eval_root", required=True)
    ap.add_argument("--u14m_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.checkpoints:
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.out_dir, f"{name}.json")
        if os.path.exists(out_path):
            print(f"[skip] {out_path} exists", flush=True)
            continue
        model, conv, cfg = load_model(path, device)
        print(f"{name}: pe_type={cfg.get('pe_type')} fs={cfg.get('feature_stride')}", flush=True)
        out = {"checkpoint": path, "pe_type": cfg.get("pe_type"), "six": {}, "u14m": {}, "n": {}}
        for key, root, sets in (("six", args.eval_root, EVAL_BENCHMARKS),
                                ("u14m", args.u14m_root, U14M_BENCHMARKS)):
            for d, disp in sets.items():
                ds = LmdbDataset(os.path.join(root, d), conv)
                acc = evaluate_dataset(model, ds, conv, device, batch_size=args.batch_size,
                                       num_workers=args.num_workers, max_len=conv.max_len + 2)
                out[key][disp], out["n"][disp] = acc, len(ds)
                print(f"  {disp:15s} {acc:6.2f}  (n={len(ds)})", flush=True)
        out["six"]["Avg"] = sum(out["six"].values()) / len(EVAL_BENCHMARKS)
        out["u14m"]["U"] = sum(out["u14m"].values()) / len(U14M_BENCHMARKS)
        print(f"  Avg {out['six']['Avg']:.2f}   U {out['u14m']['U']:.2f}", flush=True)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, out_path)


if __name__ == "__main__":
    main()
