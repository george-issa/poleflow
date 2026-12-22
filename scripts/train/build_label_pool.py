"""The pool of training labels: every truth a training run draws, built once.

For every beta of the bank's grid, draw `--n-motif` labels of pole motifs and
`--n-exact` labels of exactly diagonalised models, as the generator draws them
during training, and take the bank's entries with their exact spectra and
lines.  A share `--held-fraction` is kept out of training: further draws of
motifs and exact models, and that share of every family of the bank.

    python scripts/train/build_label_pool.py --bank out/step3/bank_lines/label_bank_merged.pt \
        --out out/step3/pool/label_pool.pt --workers 14

`train_flow.py --pool` reads the file and makes each batch on the training
device: labels indexed from the pool, then the spectrum, G(tau) and the noise.
The defaults hold as many motif and exact labels as a run of 60000 steps at
batch 128 draws.  The file records the code version, the seed, the settings
and the checksum of the bank, and `<pool>.json` repeats them.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")


def code_version():
    """The commit of the checkout, marked when tracked files differ from it; None outside git."""
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    from poleflow.data.exact_models import EXACT_DISCRETE
    from poleflow.data.label_pool import build_pool, file_sha256

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-motif", type=int, default=400_000, help="per beta")
    ap.add_argument("--n-exact", type=int, default=100_000, help="per beta")
    ap.add_argument("--held-fraction", type=float, default=0.05)
    ap.add_argument("--betas", type=float, nargs="+", default=None, help="default: the bank's")
    ap.add_argument("--exact-families", nargs="+", default=list(EXACT_DISCRETE))
    ap.add_argument("--p-max", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    def progress(done, total):
        if done % max(1, total // 20) == 0 or done == total:
            print(f"  {done}/{total} chunks  ({time.time() - t0:.0f}s)", flush=True)

    import poleflow
    provenance = {"code": code_version(), "package": poleflow.__version__,
                  "built": time.strftime("%Y-%m-%d")}
    pool = build_pool(bank=args.bank, n_motif=args.n_motif, n_exact=args.n_exact, betas=args.betas,
                      held_fraction=args.held_fraction, seed=args.seed, workers=args.workers,
                      chunk=args.chunk, settings={"P_max": args.p_max},
                      exact_families=tuple(args.exact_families), provenance=provenance, progress=progress)
    pool.meta["wall_seconds"] = time.time() - t0
    pool.save(args.out)
    report = {**{k: v for k, v in pool.meta.items() if k != "bank"},
              "bank": pool.meta["bank"] and {k: v for k, v in pool.meta["bank"].items() if k != "meta"},
              "counts": pool.counts(), "sha256": file_sha256(args.out),
              "megabytes": args.out.stat().st_size / 1e6}
    Path(str(args.out) + ".json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["counts"]))
    print(f"saved -> {args.out}  ({report['megabytes']:.0f} MB, wall {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
