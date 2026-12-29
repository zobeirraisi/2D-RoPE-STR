"""
Table 2, PARSeq row: linear position probe on the PARSeq encoder-input tokens, i.e. the ``patch_embed``
output (before the learned ``pos_embed``; the rope2d variant has none). Same images, split, targets and
ridge probe as position_probe.py, whose functions are reused. Needs the PARSeq checkout with
patches/parseq_rope2d.patch, and its Python environment.

Usage:
    python position_probe_parseq.py ../third_party/parseq/runs/parseq_*_s[0-2]/checkpoints/final.ckpt \
        --eval_root data_lmdb_release/evaluation --out_dir results/followup/probe
Env: PARSEQ_DIR (../third_party/parseq)
"""
import argparse
import os
import sys

import torch

from position_probe import extract, read_images, ridge_probe, split, write

# Location of the patched PARSeq checkout (see README)
PARSEQ_DIR = os.environ.get('PARSEQ_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          '..', 'third_party', 'parseq')
sys.path.insert(0, PARSEQ_DIR)
from strhub.data.module import SceneTextDataModule  # noqa: E402
from strhub.models.utils import load_from_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+')
    ap.add_argument('--eval_root', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    images = read_images(args.eval_root)
    train_idx, test_idx = split(len(images))
    print(f'{len(images)} images: {len(train_idx)} train / {len(test_idx)} test', flush=True)
    for path in args.checkpoints:
        system = load_from_checkpoint(path).eval().to('cuda')
        enc = system.model.encoder
        H, W = enc.patch_embed.grid_size
        transform = SceneTextDataModule.get_transform(system.hparams.img_size)

        def tokens(x):
            t = enc.patch_embed(x)  # (B, H*W, D), row-major, no position added yet
            return t.view(t.shape[0], H, W, t.shape[-1])

        t = extract(images, transform, tokens)
        info = ridge_probe(t, train_idx, test_idx)
        pos = system.hparams.get('pos_enc', 'learned')
        info.update(model=os.path.relpath(path, PARSEQ_DIR), pe_type=f'parseq_{pos}', grid=[H, W], dim=t.shape[-1],
                    n_images=len(images))
        run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
        write(args.out_dir, run, info)
        del system, t
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
