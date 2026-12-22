"""Train the flow model (models/flow.py) on draws of the training prior.

Each step draws a batch of spectra with exact pole labels (pole motifs, smooth
and lattice spectra from the bank, broadened lines of exactly diagonalised
models), their G(tau) with correlated noise of one size, and regresses the
flow-matching velocity.  `scripts/train/run_training.sh` holds the arguments
of the published model.

    python scripts/train/train_flow.py --out out/flow/F_6k.pt --steps 6000 --device mps

With `--pool` the truths come from a pool built by `scripts/train/build_label_pool.py`
and only the spectrum, G(tau) and the noise are computed at each step, on the
device.  The evaluation loss is then taken on the pool's held-out labels.

Every run writes `<out>.run.json` beside the checkpoint: the arguments, the
number of parameters, the device, the evaluation losses, the wall time and
where a step spends its time (building the batch, the model), measured on
every tenth step with the device brought to rest before each reading.  The
cost of a step follows the length of its time grid, 9 to 401 slices, so a
run of a few hundred steps gives a rough figure only.
"""
import argparse
import copy
import json
import math
import platform
import sys
import time

sys.path.insert(0, "src")

import torch

from poleflow.data.pole_prior import PolePriorGenerator
from poleflow.models.flow import FlowPosterior, load_flow, save_flow


TIMED_EVERY = 10


def at_rest(dev):
    """Wait for the device's queued work, so that a clock reading means what it says."""
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(dev).startswith("mps"):
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--flow-layers", type=int, default=4)
    ap.add_argument("--no-ot", action="store_true", help="index pairing instead of Hungarian")
    ap.add_argument("--smooth-bank", default=None)
    ap.add_argument("--pool", default=None,
                    help="a pool of labels: it holds the bank and the exact families, "
                         "so --smooth-bank and --exact-families are left out")
    ap.add_argument("--p-smooth", type=float, default=0.0)
    # a beta grid, exactly diagonalised models, the ranges of noise and of the time step
    ap.add_argument("--beta-choices", type=float, nargs="+", default=None,
                    help="draw each batch's beta from this grid (must match the bank's)")
    ap.add_argument("--p-exact", type=float, default=0.0,
                    help="fraction of truths from exactly diagonalised models")
    ap.add_argument("--exact-families", nargs="+", default=None,
                    help="restrict the exactly diagonalised models to these families "
                         "(default: all; a leave-out arm names the ones it keeps)")
    ap.add_argument("--noise-range", type=float, nargs=2, default=(3e-5, 3e-2))
    ap.add_argument("--dtau-choices", type=float, nargs="+",
                    default=(0.05, 0.1, 0.125, 0.2, 0.25))
    ap.add_argument("--max-ntau", type=int, default=401)
    ap.add_argument("--coords-from", default=None,
                    help="take the standardisation of the token coordinates from this checkpoint. "
                         "The loss is in its units, so two models are compared by their losses only "
                         "when they share it.  With --pool it is fitted on the pool, the same for "
                         "every run of a recipe; without, on 8 batches of the generator")
    ap.add_argument("--name", default=None, help="recipe name stored in the checkpoint")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    kw = {}
    pool = held_gen = None
    if args.pool is not None:
        from poleflow.data.label_pool import LabelPool, PooledGenerator
        if args.smooth_bank is not None or args.exact_families is not None:
            raise SystemExit("--pool holds the bank and the exact families: "
                             "leave out --smooth-bank and --exact-families")
        pool = LabelPool.load(args.pool)
        if pool.meta["settings"]["P_max"] > 12:
            raise SystemExit(f"the pool's labels have {pool.meta['settings']['P_max']} poles, the model 12")
        kw = dict(p_smooth=args.p_smooth, p_exact=args.p_exact, device=dev,
                  beta_choices=None if args.beta_choices is None else tuple(args.beta_choices),
                  noise_scale_range=tuple(args.noise_range), dtau_choices=tuple(args.dtau_choices),
                  max_ntau=args.max_ntau)
        gen = PooledGenerator(pool, split="train", **kw)
        held_gen = PooledGenerator(pool, split="held", **kw)
    else:
        if args.p_smooth > 0:
            kw = dict(smooth_bank=args.smooth_bank, p_smooth=args.p_smooth)
        if args.beta_choices is not None:
            kw["beta_choices"] = tuple(args.beta_choices)
        if args.exact_families is not None:
            kw["exact_families"] = tuple(args.exact_families)
        gen = PolePriorGenerator(omega_c=20.0, P_max=12, residue_mode="dispersive",
                                 beta_range=(8.0, 8.0), device=dev, p_exact=args.p_exact,
                                 noise_scale_range=tuple(args.noise_range),
                                 dtau_choices=tuple(args.dtau_choices), max_ntau=args.max_ntau,
                                 **kw)
    gen.seed_scalars(args.seed)
    rng = torch.Generator(device=dev).manual_seed(args.seed)
    grng = torch.Generator().manual_seed(args.seed + 7)

    model = FlowPosterior(num_poles=12, d_model=args.d_model, enc_layers=args.enc_layers,
                          flow_layers=args.flow_layers)
    if args.coords_from is not None:
        given = load_flow(args.coords_from).coords
        if abs(given.gamma_min - model.coords.gamma_min) > 1e-12 or abs(given.D - model.coords.D) > 1e-12:
            raise SystemExit(f"{args.coords_from} has other token coordinates than this model")
        model.coords.mean.copy_(given.mean)
        model.coords.std.copy_(given.std)
    elif pool is not None:
        # from the pool, evenly over the betas: one standardisation for every run of this recipe
        model.coords.fit([{k: v for k, v in lab.items() if k != "n_true"} for lab in gen.label_sample()])
    else:
        # standardise the token coordinates on prior draws held apart from training
        with gen.fixed_scalars(10_000):
            fit = [gen.batch(256, torch.Generator(device=dev).manual_seed(10_000 + k)).poles_true
                   for k in range(8)]
        model.coords.fit([{k: v.cpu() for k, v in f.items() if k != "n_true"} for f in fit])
    coords = {"mean": [float(v) for v in model.coords.mean], "std": [float(v) for v in model.coords.std],
              "from": "checkpoint" if args.coords_from is not None else "pool" if pool is not None else "8 batches"}
    model.to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        q = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))

    # fixed held-out batches for the eval loss (bit-identical every eval); with a pool they
    # are made of labels no training batch draws
    held_src = held_gen if held_gen is not None else gen
    with held_src.fixed_scalars(20_000):
        held = [held_src.batch(args.batch_size,
                               torch.Generator(device=dev).manual_seed(20_000 + k))
                for k in range(4)]

    def eval_loss(m):
        m.eval()
        g = torch.Generator().manual_seed(123)
        with torch.no_grad():
            return sum(float(m.loss(b, ot_pairing=not args.no_ot, generator=g))
                       for b in held) / len(held)

    print(f"flow posterior: {model.num_parameters():,} parameters, {args.steps} steps, "
          f"batch {args.batch_size}, device {dev}", flush=True)
    t0 = time.time()
    hist = []
    clock = {"steps": 0, "batch": 0.0, "model": 0.0}
    for step in range(args.steps):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        model.train()
        timed = step % TIMED_EVERY == TIMED_EVERY - 1
        if timed:
            at_rest(dev)
            t_a = time.perf_counter()
        batch = gen.batch(args.batch_size, rng)
        if timed:
            at_rest(dev)
            t_b = time.perf_counter()
        loss = model.loss(batch, ot_pairing=not args.no_ot, generator=grng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if timed:
            at_rest(dev)
            clock["steps"] += 1
            clock["batch"] += t_b - t_a
            clock["model"] += time.perf_counter() - t_b
        if step % 100 == 0:
            print(f"[{step:>6}] loss {float(loss):.4f}  lr {lr_at(step):.2e}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % max(args.steps // 12, 1) == 0 or step + 1 == args.steps:
            el, ee = eval_loss(model), eval_loss(ema)
            hist.append({"step": step + 1, "eval_loss": el, "eval_loss_ema": ee})
            print(f"[eval @ {step + 1}] loss {el:.4f}  ema {ee:.4f}", flush=True)
            save_flow(ema.cpu(), args.out + ".partial", step=step + 1, history=hist)
            ema.to(dev)
    recipe = {k: v for k, v in vars(args).items()}
    # families this run never saw: those missing from the bank and from the diagonalised models
    from poleflow.data.exact_models import EXACT_DISCRETE
    if pool is not None:
        from poleflow.data.label_pool import file_sha256
        bank_meta = (pool.meta["bank"] or {}).get("meta") or {}
        families = pool.meta["exact_families"]
        recipe["pool"] = {"sha256": file_sha256(args.pool), "counts": pool.counts(),
                          **{k: pool.meta.get(k) for k in ("seed", "code", "built", "held_fraction")}}
    else:
        bank_meta = getattr(gen.smooth_bank, "meta", None) or {}
        families = args.exact_families
    left = set(bank_meta.get("left_out") or [])
    if args.p_exact > 0 and families is not None:
        left |= set(EXACT_DISCRETE) - set(families)
    recipe["left_out"] = sorted(left)
    recipe["coords"] = coords
    recipe.update(noise_lo=args.noise_range[0], noise_hi=args.noise_range[1],
                  beta_choices=list(args.beta_choices or [8.0]))
    wall = time.time() - t0
    n = max(clock["steps"], 1)
    step_ms = 1e3 * (clock["batch"] + clock["model"]) / n
    timing = {"steps_timed": clock["steps"], "batch_ms": 1e3 * clock["batch"] / n,
              "model_ms": 1e3 * clock["model"] / n, "step_ms": step_ms,
              "batch_share": clock["batch"] / max(clock["batch"] + clock["model"], 1e-12),
              "spectra_per_second": 1e3 * args.batch_size / max(step_ms, 1e-12),
              "steps_per_second_wall": args.steps / max(wall, 1e-12)}
    machine = {"device": str(dev), "machine": platform.machine(), "system": platform.system(),
               "torch": str(torch.__version__), "threads": torch.get_num_threads(),
               "accelerator": torch.cuda.get_device_name() if str(dev).startswith("cuda") else None}
    n_par = model.num_parameters()
    save_flow(ema.cpu(), args.out, steps=args.steps, history=hist, recipe=recipe,
              wall_seconds=wall, timing=timing, machine=machine)
    from poleflow import __version__
    with open(args.out + ".run.json", "w") as fh:
        json.dump({"name": args.name, "poleflow": __version__, "parameters": n_par, "steps": args.steps,
                   "wall_seconds": wall, "timing": timing, "machine": machine, "recipe": recipe,
                   "history": hist}, fh, indent=1, default=str)
    print(f"a step: {step_ms:.0f} ms, of which the batch {timing['batch_ms']:.0f} ms "
          f"({100 * timing['batch_share']:.0f}%); {timing['spectra_per_second']:.0f} spectra per second")
    print(f"saved -> {args.out}  (wall {wall:.0f}s), {args.out}.run.json")
    print(json.dumps(hist[-1]))


if __name__ == "__main__":
    main()
