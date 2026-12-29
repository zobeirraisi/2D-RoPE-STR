"""
Table 6: evaluate a PARSeq checkpoint on the six standard benchmarks (IC13-1015/IC15-2077) and the seven
Union14M-B subsets with the protocol of PARSeq's test.py (36-char, case-insensitive), and write a JSON:

    {"six": {bench: acc, ..., "Avg": mean of six}, "u14m": {subset: acc, ..., "U": mean of seven},
     "n": {set: evaluated samples}, "checkpoint": ..., "pos_enc": ...}

The data root must contain test/<set> for every set in SIX and U14M below (symlinks are fine). Needs the
PARSeq checkout with patches/parseq_rope2d.patch, and its Python environment.

Usage:
    python eval_union14m_parseq.py ../third_party/parseq/runs/parseq_rope2d_s0/checkpoints/final.ckpt \
        --data_root <data root> --out results/followup/u14m_parseq/parseq_rope2d_s0.json
Env: PARSEQ_DIR (../third_party/parseq)
"""
import argparse
import json
import os
import string
import sys

import torch
from tqdm import tqdm

# Location of the patched PARSeq checkout (see README)
PARSEQ_DIR = os.environ.get('PARSEQ_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          '..', 'third_party', 'parseq')
sys.path.insert(0, PARSEQ_DIR)
from strhub.data.module import SceneTextDataModule  # noqa: E402
from strhub.models.utils import load_from_checkpoint  # noqa: E402

SIX = {'IIIT5k': 'IIIT5K', 'SVT': 'SVT', 'IC13_1015': 'IC13', 'IC15_2077': 'IC15', 'CUTE80': 'CUTE80',
       'SVTP': 'SVTP'}
U14M = {'artistic': 'Artistic', 'contextless': 'Contextless', 'curve': 'Curve', 'general': 'General',
        'multi_oriented': 'Multi-Oriented', 'multi_words': 'Multi-Words', 'salient': 'Salient'}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--out', required=True)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    charset_test = string.digits + string.ascii_lowercase
    model = load_from_checkpoint(args.checkpoint, charset_test=charset_test).eval().to(args.device)
    hp = model.hparams
    dm = SceneTextDataModule(args.data_root, '_unused_', hp.img_size, hp.max_label_length, hp.charset_train,
                             hp.charset_test, args.batch_size, args.num_workers, False)
    acc, n = {}, {}
    for name, dl in dm.test_dataloaders(list(SIX) + list(U14M)).items():
        total = correct = 0
        for imgs, labels in tqdm(iter(dl), desc=name, mininterval=30):
            res = model.test_step((imgs.to(model.device), labels), -1)['output']
            total += res.num_samples
            correct += res.correct
        acc[name], n[name] = 100.0 * correct / total, total
        print(f'{name:15s} {acc[name]:6.2f}  (n={total})', flush=True)

    six = {SIX[k]: acc[k] for k in SIX}
    six['Avg'] = sum(six.values()) / len(SIX)
    u14m = {U14M[k]: acc[k] for k in U14M}
    u14m['U'] = sum(u14m.values()) / len(U14M)
    out = {'checkpoint': os.path.relpath(args.checkpoint, PARSEQ_DIR), 'pos_enc': hp.get('pos_enc', 'learned'),
           'six': six, 'u14m': u14m, 'n': n}
    print('six  ', '  '.join(f'{k} {v:.2f}' for k, v in six.items()))
    print('u14m ', '  '.join(f'{k} {v:.2f}' for k, v in u14m.items()))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
