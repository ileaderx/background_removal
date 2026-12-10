"""Train the proposed lightweight GAN or the thesis pix2pix baseline.

Examples (CPU):
    # proposed shadow-removal model, 120-minute budget
    python scripts/train.py --task shadow --model lite --minutes 120 --out runs/shadow_lite_L

    # background removal (alpha-matte GAN) on DUTS-TR
    python scripts/train.py --task matte --model lite --minutes 120 --out runs/matte_lite_L

    # thesis baseline (pix2pix U-Net-256), same wall-clock budget
    python scripts/train.py --task shadow --model pix2pix --minutes 120 --out runs/shadow_pix2pix

On a GPU add ``--device cuda`` and use ``--iters`` instead of ``--minutes``.
Training resumes automatically from ``<out>/ckpt.pt`` if it exists. ``--stop-at N`` ends
a run after N iterations while keeping the learning-rate schedule of ``--iters``; on a run
whose checkpoint is already at N it only writes ``final.pt``. ``--pause-at N`` saves a
checkpoint after N iterations and exits, so that a long run can be split into parts.

Fine-tuning for the app: ``--init-from runs/<run>/ckpt.pt`` starts a new schedule from the
generator (EMA weights), discriminator and EMA of a finished run, and ``--phone-aug`` adds
the changes of photos uploaded to the app (``deshade.data.phone_augment``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deshade.data import DUTSTrain, ISTDTrain, phone_augment  # noqa: E402
from deshade.guided_filter import fast_guided_upsample_torch, rgb_to_gray_torch  # noqa: E402
from deshade.losses import bce_prob, l1, lsgan_d, lsgan_g, masked_l1, soft_iou_loss  # noqa: E402
from deshade.models import (  # noqa: E402
    LitePatchDiscriminator,
    Pix2PixDiscriminator,
    Pix2PixGenerator,
    build_lite,
    count_parameters,
    relight,
    shadow_output,
)
from deshade.train_utils import EMA, Timer, lr_factor, save_checkpoint  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["shadow", "matte"], required=True)
    ap.add_argument("--model", choices=["lite", "pix2pix"], default="lite")
    ap.add_argument("--size", choices=["large", "small"], default="large")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=0, help="total iterations (0 = use --minutes)")
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="wall-clock training budget: training stops once it is used up")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="stop after this many iterations, keeping the learning-rate schedule of --iters")
    ap.add_argument("--pause-at", type=int, default=0,
                    help="save a checkpoint after this many iterations and exit without final.pt (resume later)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-enc-mult", type=float, default=0.5)
    ap.add_argument("--modeB-prob", type=float, default=0.5, help="share of decoupled-resolution iterations")
    ap.add_argument("--no-adv", action="store_true")
    ap.add_argument("--no-mask", action="store_true", help="shadow: drop the auxiliary mask head loss")
    ap.add_argument("--output", choices=["relight", "rgb"], default="relight")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--lambda-rec", type=float, default=100.0)
    ap.add_argument("--lambda-mask", type=float, default=10.0)
    ap.add_argument("--lambda-adv", type=float, default=1.0)
    ap.add_argument("--gf-radius", type=int, default=2)
    ap.add_argument("--gf-eps", type=float, default=1e-3)
    ap.add_argument("--init-from", help="start a new schedule from the weights of this checkpoint (ckpt.pt)")
    ap.add_argument("--phone-aug", action="store_true", help="exposure, colour cast, noise and JPEG changes")
    ap.add_argument("--warmup", type=int, default=200, help="learning-rate warm-up iterations")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--snapshot-every", type=int, default=0, help="also keep generator snapshots every N its")
    ap.add_argument("--log-every", type=int, default=25)
    return ap.parse_args()


def half_size(n: int) -> int:
    """Half of n, snapped to a multiple of 32 (network stride)."""
    return max(32, int(n / 2 / 32 + 0.5) * 32)


def main():
    args = parse()
    if not (args.iters or args.minutes):
        sys.exit("give --iters or --minutes")
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    # bfloat16 autocast on CPUs and on GPUs that support it (no loss scaling needed); FP32 otherwise
    use_bf16 = (not args.no_bf16) and (dev.type == "cpu" or (dev.type == "cuda" and torch.cuda.is_bf16_supported()))
    amp_dtype = torch.bfloat16
    use_amp = use_bf16
    cl = torch.channels_last

    # ------------------------------------------------------------------ data
    if args.task == "shadow":
        data = ISTDTrain(seed=args.seed)
    else:
        data = DUTSTrain(seed=args.seed)

    # ---------------------------------------------------------------- models
    baseline = args.model == "pix2pix"
    if baseline:
        # thesis configuration: batch 1, Adam lr 1e-4, BCE GAN, L1 weight 98
        args.bs, args.lr, args.modeB_prob, args.lambda_rec = 1, 1e-4, 0.0, 98.0
        G = Pix2PixGenerator().to(dev)
        D = Pix2PixDiscriminator().to(dev)
        optG = torch.optim.Adam(G.parameters(), lr=args.lr)
        optD = torch.optim.Adam(D.parameters(), lr=args.lr)
        ema = None
    else:
        G = build_lite(args.task, args.size, pretrained=not args.no_pretrained,
                       attention=not args.no_attention, output=args.output).to(dev)
        D = LitePatchDiscriminator().to(dev)
        enc = list(G.encoder.parameters())
        enc_ids = {id(p) for p in enc}
        rest = [p for p in G.parameters() if id(p) not in enc_ids]
        optG = torch.optim.Adam([{"params": enc, "lr_mult": args.lr_enc_mult}, {"params": rest, "lr_mult": 1.0}],
                                lr=args.lr, betas=(0.5, 0.999))
        optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
        ema = EMA(G)
    G = G.to(memory_format=cl)
    D = D.to(memory_format=cl)

    # ---------------------------------------------------------------- resume
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    it, total, elapsed = 0, args.iters, 0.0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"])
        optD.load_state_dict(ck["optD"])
        if ema is not None:
            ema.model.load_state_dict(ck["G_ema"])
        it, total, elapsed = ck["it"], ck["total"], ck["elapsed"]
        data.gen.manual_seed(args.seed + it)
        print(f"resumed at iteration {it}/{total}, {elapsed/60:.1f} min elapsed", flush=True)
    elif args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        start = ck["G_ema"] if ck.get("G_ema") is not None else ck["G"]
        G.load_state_dict(start)
        D.load_state_dict(ck["D"])
        if ema is not None:
            ema.model.load_state_dict(start)
        print(f"initialised from {args.init_from} (iteration {ck['it']})", flush=True)

    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log = open(os.path.join(args.out, "log.txt"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"G params {count_parameters(G)/1e6:.3f} M | D params {count_parameters(D)/1e6:.3f} M | "
        f"task={args.task} model={args.model} bf16={use_bf16}")

    def autocast():
        return torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp)

    bce_logits = F.binary_cross_entropy_with_logits
    timer = Timer(elapsed)
    t_window, n_window = time.time(), 0
    budget_s = args.minutes * 60.0
    meters = {}

    G.train()
    D.train()
    while True:
        if total and it >= total:
            break
        if args.stop_at and it >= args.stop_at:
            break
        if args.pause_at and it >= args.pause_at:
            save_checkpoint(ckpt_path, G=G.state_dict(), D=D.state_dict(), optG=optG.state_dict(),
                            optD=optD.state_dict(), G_ema=ema.model.state_dict() if ema else None,
                            it=it, total=total, elapsed=timer.elapsed(), args=vars(args))
            say(f"paused at iteration {it} after {timer.elapsed()/60:.1f} min; run again to resume")
            return
        if budget_s and timer.elapsed() >= budget_s:
            break
        if not total and it >= 60 and not baseline:
            # estimate the number of iterations that fit into the time budget (for the learning-rate
            # schedule; the constant-rate baseline simply trains until the budget is used up)
            per_it = timer.elapsed() / it
            total = max(it + 1, int(budget_s / per_it))
            say(f"time budget {args.minutes:.0f} min -> {total} iterations ({per_it:.2f} s/it)")
        sched_total = total if total else max(1000, int(budget_s / 1.0))
        # thesis baseline: constant learning rate (Keras Adam without schedule)
        f = 1.0 if baseline else lr_factor(it, sched_total, warmup=args.warmup)
        for g in optG.param_groups:
            g["lr"] = args.lr * f * g.get("lr_mult", 1.0)
        for g in optD.param_groups:
            g["lr"] = args.lr * f

        mode = "B" if (torch.rand(1).item() < args.modeB_prob) else "A"
        raw = data.batch(args.bs, mode)
        if args.phone_aug:
            raw = phone_augment(raw, args.task, data.gen)
        batch = {k: v.to(dev).contiguous(memory_format=cl) for k, v in raw.items()}
        x = batch["x"]
        adv = (not args.no_adv) and mode == "A"
        logs = {}

        # ------------------------------------------------------ forward G
        if baseline:
            xs = x * 2 - 1
            with autocast():
                out_s = G(xs)
            out = (out_s.float() + 1) / 2
            if args.task == "shadow":
                target = batch["y"]
            else:
                target = x * batch["mask"]
            ts = target * 2 - 1
            with autocast():
                d_real, d_fake = D(xs, ts), D(xs, out_s.detach())
            lossD = 0.5 * (bce_logits(d_real.float(), torch.ones_like(d_real.float()))
                           + bce_logits(d_fake.float(), torch.zeros_like(d_fake.float())))
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()
            with autocast():
                d_gen = D(xs, out_s)
            loss_adv = bce_logits(d_gen.float(), torch.ones_like(d_gen.float()))
            loss_rec = l1(out, target)
            lossG = loss_adv + args.lambda_rec * loss_rec
            logs.update(D=lossD.item(), adv=loss_adv.item(), L1=loss_rec.item())
        elif args.task == "shadow":
            m, y = batch["mask"], batch["y"]
            if mode == "A":
                with autocast():
                    maps = G(x)
                maps = maps.float()
                out, mlogit = shadow_output(x, maps, args.output)
                m_net = m
            else:
                net_hw = (half_size(x.shape[2]), half_size(x.shape[3]))
                x_lr = F.interpolate(x, size=net_hw, mode="bilinear", align_corners=False, antialias=True)
                with autocast():
                    maps = G(x_lr.contiguous(memory_format=cl))
                maps = maps.float()
                if args.output == "relight":
                    maps_hr = fast_guided_upsample_torch(rgb_to_gray_torch(x_lr), maps[:, :6], rgb_to_gray_torch(x),
                                                         args.gf_radius, args.gf_eps)
                    out = relight(x, maps_hr)
                    mlogit = maps[:, 6:7]
                else:
                    rgb_lr, mlogit = shadow_output(x_lr, maps, "rgb")
                    out = F.interpolate(rgb_lr, size=x.shape[-2:], mode="bilinear", align_corners=False)
                m_net = F.interpolate(m, size=net_hw, mode="bilinear", align_corners=False, antialias=True)
            loss_rec = l1(out, y) + masked_l1(out, y, m)
            lossG = args.lambda_rec * loss_rec
            logs[f"L1{mode}"] = loss_rec.item()
            if not args.no_mask:
                loss_mask = bce_logits(mlogit, m_net)
                lossG = lossG + args.lambda_mask * loss_mask
                logs["mask"] = loss_mask.item()
            if adv:
                with autocast():
                    d_real, d_fake = D(x, y), D(x, out.detach())
                lossD = lsgan_d(d_real, d_fake)
                optD.zero_grad(set_to_none=True)
                lossD.backward()
                optD.step()
                with autocast():
                    d_gen = D(x, out)
                loss_adv = lsgan_g(d_gen)
                lossG = lossG + args.lambda_adv * loss_adv
                logs.update(D=lossD.item(), adv=loss_adv.item())
        else:  # matte
            m = batch["mask"]
            if mode == "A":
                with autocast():
                    logit = G(x)
                logit = logit.float()
                alpha = torch.sigmoid(logit)
                loss_sup = bce_logits(logit, m) + soft_iou_loss(alpha, m)
            else:
                net_hw = (half_size(x.shape[2]), half_size(x.shape[3]))
                x_lr = F.interpolate(x, size=net_hw, mode="bilinear", align_corners=False, antialias=True)
                with autocast():
                    logit = G(x_lr.contiguous(memory_format=cl))
                logit = logit.float()
                a_lr = torch.sigmoid(logit)
                alpha = fast_guided_upsample_torch(rgb_to_gray_torch(x_lr), a_lr, rgb_to_gray_torch(x),
                                                   args.gf_radius, args.gf_eps).clamp(0, 1)
                m_lr = F.interpolate(m, size=net_hw, mode="bilinear", align_corners=False, antialias=True)
                loss_sup = bce_prob(alpha, m) + soft_iou_loss(alpha, m) + 0.5 * bce_logits(logit, m_lr)
            comp, comp_gt = x * alpha, x * m
            loss_comp = l1(comp, comp_gt)
            lossG = 10.0 * loss_sup + 10.0 * loss_comp
            logs[f"sup{mode}"] = loss_sup.item()
            logs["comp"] = loss_comp.item()
            if adv:
                with autocast():
                    d_real, d_fake = D(x, comp_gt), D(x, comp.detach())
                lossD = lsgan_d(d_real, d_fake)
                optD.zero_grad(set_to_none=True)
                lossD.backward()
                optD.step()
                with autocast():
                    d_gen = D(x, comp)
                loss_adv = lsgan_g(d_gen)
                lossG = lossG + args.lambda_adv * loss_adv
                logs.update(D=lossD.item(), adv=loss_adv.item())

        optG.zero_grad(set_to_none=True)
        lossG.backward()
        optG.step()
        if ema is not None:
            ema.update(G, it)
        it += 1
        n_window += 1
        for k, v in logs.items():
            meters.setdefault(k, []).append(v)

        if it % args.log_every == 0:
            rate = (time.time() - t_window) / max(n_window, 1)
            t_window, n_window = time.time(), 0
            msg = " ".join(f"{k}={sum(v)/len(v):.4f}" for k, v in sorted(meters.items()))
            meters = {}
            eta = (total - it) * rate / 60 if total else float("nan")
            say(f"it {it}/{total} {rate:.2f}s/it lr={args.lr*f:.2e} {msg} | {timer.elapsed()/60:.1f} min, ETA {eta:.1f} min")

        done = total and it >= total
        if args.snapshot_every and it % args.snapshot_every == 0:
            snap = (ema.model if ema is not None else G).state_dict()
            torch.save({"state_dict": snap, "args": vars(args), "iters": it, "train_minutes": timer.elapsed() / 60},
                       os.path.join(args.out, f"snapshot_{it:06d}.pt"))
        if it % args.ckpt_every == 0 or done:
            save_checkpoint(ckpt_path, G=G.state_dict(), D=D.state_dict(), optG=optG.state_dict(),
                            optD=optD.state_dict(), G_ema=ema.model.state_dict() if ema else None,
                            it=it, total=total, elapsed=timer.elapsed(), args=vars(args))

    final = (ema.model if ema is not None else G).state_dict()
    torch.save({"state_dict": final, "args": vars(args), "iters": it, "train_minutes": timer.elapsed() / 60},
               os.path.join(args.out, "final.pt"))
    say(f"finished: {it} iterations in {timer.elapsed()/60:.1f} min -> {args.out}/final.pt")


if __name__ == "__main__":
    main()
