"""Fit the SPD twin detector (spd_twin.py) from healthy e08_detect logs of the deployed policy.
  python experiments/e15_fit_spd.py --out <run>/twin.pt <detect_file.pt> [<detect_file.pt> ...]"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spd_twin  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--alpha", type=float, default=0.06)
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(8)
    ds = [torch.load(f, weights_only=False) for f in a.files]
    tw = spd_twin.fit_from_detect_files(ds, alpha=a.alpha)
    tw["fit_files"] = a.files
    torch.save(tw, a.out)
    print(f"[fit_spd] {a.out}: thr {tw['thr']:.4f} from {len(ds)} files", flush=True)


if __name__ == "__main__":
    main()
