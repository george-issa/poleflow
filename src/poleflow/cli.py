r"""The ``poleflow`` command-line interface.

``poleflow continue``
    Bins in, report out.  Reads whitespace-delimited
    :math:`(N_{\rm bins} \times L_\tau)` text, detects the sign convention from
    the sum rule (and refuses to guess when neither sign works), draws spectra
    with the flow model, fits each to the data, and prints the report: the
    resolution of the data, the weight per frequency window with its interval
    next to what the data alone allow, and warnings.

``poleflow info``
    What a checkpoint is: architecture, training recipe, band table.

Everything the CLI does is a thin call into the library; nothing here is the
only way to do anything.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch

from . import __version__


def _load_measured(args):
    """Read --bins at --beta and stop with the reason if the data fit no convention."""
    from .data import read_text_bins

    if args.beta is None:
        sys.exit("--bins requires --beta")
    if not (math.isfinite(args.beta) and args.beta > 0):
        sys.exit(f"--beta must be a positive number, got {args.beta:g}.")
    if not os.path.isfile(args.bins):
        sys.exit(f"{args.bins}: no such file (--bins).")
    try:
        mg = read_text_bins(args.bins, args.beta, sign_flip=args.sign_flip,
                            dtype=torch.float64, endpoint=args.endpoint)
    except ValueError as e:
        sys.exit(f"{args.bins}: {e}\nRefusing to continue.")
    try:
        print(mg.summary(args.min_eigenvalue, held_out=True))
    except ValueError as e:                          # no time slice left to fit
        sys.exit(f"{args.bins}: {e}\nRefusing to continue.")
    print()
    sr = mg.check_sum_rule()
    if not sr["ok"]:
        sys.exit(f"G(0)+G(beta) = {sr['norm']:.6f}, expected 1 within {sr.get('tolerance', 5e-3):.2g} "
                 f"(four standard errors of the sum over the bins, at least 0.005). "
                 f"If the sign or the time grid was read wrongly, state them: --sign-flip or "
                 f"--no-sign-flip, --endpoint included or --endpoint missing. Otherwise this is "
                 f"not a fermionic single-particle G of unit weight. "
                 f"Refusing to continue: a wrong convention produces a confident, wrong spectrum.")
    return mg


def _add_bins_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--bins", required=True, metavar="FILE",
                    help="whitespace-delimited (N_bins x L_tau) text file, "
                         "tau = 0 ... beta, or 0 ... beta - dtau (see --endpoint)")
    ap.add_argument("--beta", type=float, required=True,
                    help="inverse temperature of the simulation")
    ap.add_argument("--sign-flip", dest="sign_flip", action="store_true",
                    default=None,
                    help="force G -> -G (default: detect from the sum rule)")
    ap.add_argument("--no-sign-flip", dest="sign_flip", action="store_false",
                    help="force no negation")
    ap.add_argument("--endpoint", choices=("auto", "included", "missing"), default="auto",
                    help="whether the last column is tau = beta ('included') or beta - dtau "
                         "('missing': G(beta) = 1 - G(0) is appended). Default: decided from "
                         "the data, and the run stops if they fit neither")


def _load_flow(path: str):
    from .models.flow import load_flow

    if not os.path.isfile(path):
        sys.exit(f"{path}: no such file (--checkpoint).")
    try:
        return load_flow(path)
    except Exception:                                 # not a flow checkpoint, or not a file torch can read
        sys.exit(f"{path}: not a checkpoint of this package (--checkpoint).")


def cmd_continue(args) -> None:
    from .posterior import check_measured, continue_measured
    from .resolution import check_edges

    flow = _load_flow(args.checkpoint)
    if args.edges is not None:
        try:
            check_edges(args.edges)
        except ValueError as e:
            sys.exit(f"--edges: {e}.")
    mg = _load_measured(args)
    try:
        check_measured(mg)
    except ValueError as e:
        sys.exit(f"{args.bins}: {e}")
    print(f"model: flow posterior, {sum(p.numel() for p in flow.parameters()):,} parameters, "
          f"{flow.P} poles per sample")
    omega = np.linspace(args.omega_min, args.omega_max, args.n_omega)
    rep = continue_measured(flow, mg, min_eigenvalue=args.min_eigenvalue,
                            n_samples=args.samples, omega=omega, discrete=args.discrete,
                            positive=True if args.positive else None,
                            firm=False if args.no_second_fit else None,
                            edges=args.edges, sigma_floor=args.sigma_floor,
                            generator=torch.Generator().manual_seed(args.seed))
    print(rep.summary())
    if args.out:
        rep.save(args.out)
        print(f"\nsaved -> {args.out} (+.json)")
    if args.figure:
        rel = rep.diagnostics.get("relative_error_bar")
        rep.plot(args.figure, title=f"{os.path.basename(mg.label or 'dataset')}: beta = {mg.beta:g}, "
                                    f"{mg.n_bins} bins"
                 + (f", relative error bar {rel:.0e}" if rel else ""))
        print(f"figure -> {args.figure}")


def cmd_info(args) -> None:
    if not os.path.isfile(args.checkpoint):
        sys.exit(f"{args.checkpoint}: no such file (--checkpoint).")
    try:                                              # tensors, numbers and strings only: no code runs on load
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ck = None
    if not isinstance(ck, dict) or ck.get("format") != "flow-1":
        sys.exit(f"{args.checkpoint}: not a checkpoint of this package (--checkpoint).")
    # checkpoints written before the package was renamed carry the version under the old name
    version = ck.get("poleflow_version") or ck.get("spevae_version")
    print(f"format {ck.get('format')}" + (f"  written by poleflow {version}" if version else ""))
    side = str(args.checkpoint) + ".bands.json"
    inside = bool((ck.get("meta") or {}).get("band_calibration"))
    print("band table: " + ("in the checkpoint" if inside else f"{side}" if os.path.exists(side)
                            else f"none ({side} not found): sharp-window intervals are plain sample quantiles"))
    print("config:")
    for k, v in ck.get("config", {}).items():
        print(f"  {k:>22} = {v}")
    meta = ck.get("meta", {})
    if meta:
        print("meta:")
        for k, v in meta.items():
            s = str(v)
            print(f"  {k:>22} = {s[:100] + '...' if len(s) > 100 else s}")


def main(argv=None) -> None:
    try:                                             # a batch job shows its progress as it goes
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(
        prog="poleflow",
        description="Analytic continuation of imaginary-time Green's functions "
                    "to spectral functions written as a sum of poles.")
    ap.add_argument("--version", action="version", version=f"poleflow {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("continue", help="continue G(tau) bins to A(omega)",
                       description="Continue G(tau) bins to A(omega).  Prints the "
                       "report: the band of A(omega), how well the samples fit "
                       "the bins, the resolution of the data, the weight per "
                       "frequency window (edges as soft as that resolution) with "
                       "its interval next to what the data alone allow, and "
                       "warnings.")
    _add_bins_args(c)
    c.add_argument("--checkpoint", required=True,
                   help="trained model (.pt).  It may come with a band table, "
                        "<checkpoint>.bands.json: keep the two files together")
    c.add_argument("--samples", type=int, default=200,
                   help="samples the intervals are formed from (default 200)")
    c.add_argument("--seed", type=int, default=0,
                   help="seed of the samples")
    c.add_argument("--discrete", action="store_true",
                   help="state that the spectrum is a set of discrete lines (an atom, a "
                        "molecule, a finite cluster): features at the model's minimum width "
                        "are then fitted as zero-width lines, and the window intervals of the "
                        "posterior report allow every other feature to be one sharp line")
    c.add_argument("--positive", action="store_true",
                   help="fit the samples once more in a form that cannot go negative and report "
                        "those.  For spectra of a few lines or narrow peaks; a broad peak "
                        "narrower than the data resolve is then drawn as a few sharp ones ")
    c.add_argument("--no-second-fit", action="store_true",
                   help="report the first fit alone.  By default, where no narrow features are "
                        "flagged, every sample is fitted a second time, held more firmly to the "
                        "proposal of the flow, which takes about twice as long")
    c.add_argument("--edges", type=float, nargs="+", default=None, metavar="OMEGA",
                   help="edges of the frequency windows of the report's main table, ascending "
                        "(default: chosen from the resolution of the data).  Each edge is as "
                        "soft as the data resolve at its frequency")
    c.add_argument("--sigma-floor", type=float, default=None, metavar="REL",
                   help="floor on the error bars, relative to the largest |G|: for systematic "
                        "errors that are not in the bins, such as the Trotter error of DQMC ")
    c.add_argument("--omega-min", type=float, default=-10.0,
                   help="lower end of the frequency grid of the saved curves (default -10).  The "
                        "window tables do not depend on the grid")
    c.add_argument("--omega-max", type=float, default=10.0,
                   help="upper end of that grid (default 10).  Widen it if the spectrum reaches "
                        "further: the area of the saved curve is the weight inside the grid")
    c.add_argument("--n-omega", type=int, default=4001,
                   help="points of that grid (default 4001)")
    c.add_argument("--min-eigenvalue", type=float, default=1e-10,
                   help="floor on the eigenvalues of the correlation matrix of the bins "
                        "(default 1e-10)")
    c.add_argument("--out", default=None,
                   help="write the report to this .npz, and its tables to the same name + .json")
    c.add_argument("--figure", default=None,
                   help="save the figure of the report: the spectrum with its band, the misfit "
                        "of the samples and the two window tables")
    c.set_defaults(func=cmd_continue)

    i = sub.add_parser("info", help="describe a checkpoint")
    i.add_argument("--checkpoint", required=True)
    i.set_defaults(func=cmd_info)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
