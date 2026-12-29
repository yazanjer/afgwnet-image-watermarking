"""Entry point: data preparation, training and evaluation for Paper II.

    python -m afgwnet.run data  --work W
    python -m afgwnet.run train --work W --mode afg --seed 0 [--epochs 20] [--max-steps N]
    python -m afgwnet.run eval  --work W --run afg_s0

Training (identical for every mode): Adam lr 1e-3, batch 16, 256 x 256 MS-COCO crops, K = 256 random bits,
one training distortion per mini-batch, residual projected to 40 dB (Paper I objective; warm-up from 28 dB over
the first 2,500 steps, no distortion in the first 500 steps), loss
L = BCE(message) (Paper I objective; the fidelity constraint is enforced by the projection).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = 256
BITS = 256
TARGET_PSNR = 40.0
LAMBDA_P = 0.0  # LPIPS term disabled after pilot 2 (no learning with 0.25); LPIPS is an evaluation metric
WARM_PSNR = 28.0
WARM_STEPS = 2500
NOISE_FREE = 500
EVAL_ATTACKS = ("clean", "jpeg90", "jpeg70", "jpeg50", "jpeg30", "webp75", "webp50", "blur1", "blur2",
                "noise002", "noise005", "median3", "resize075", "resize05", "crop09", "crop075",
                "bright12", "contrast08", "rotate10", "erase10")


# ----------------------------------------------------------------------------------------------- data
def _fetch(url: str, dst: Path, tries: int = 5) -> None:
    for k in range(tries):
        try:
            if not dst.exists():
                tmp = dst.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.rename(dst)
            return
        except Exception:  # noqa: BLE001
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def cmd_data(a) -> None:
    from .data import preprocess_image, read_split, verify_split

    work = Path(a.work)
    raw = work / "raw"
    for split, src in (("train", "train2017"), ("val", "train2017"), ("test", "val2017")):
        entries = read_split(HERE / "splits" / f"coco_{split}.txt")
        with open(HERE / "splits" / f"coco_{split}.txt") as f:
            hdr = "".join(l for l in f if l.startswith("#"))
        if "val2017" in hdr:
            src = "val2017"
        elif "train2017" in hdr:
            src = "train2017"
        d = raw / split
        d.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(32) as ex:
            list(ex.map(lambda e: _fetch(f"http://images.cocodataset.org/{src}/{e.name}", d / e.name), entries))
        verify_split(entries, d)
        out = work / "img" / split
        out.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            list(ex.map(lambda e: preprocess_image(d / e.name, out / (Path(e.name).stem + ".png"), SIZE), entries))
        print(split, len(entries), "ok", flush=True)
    # DIV2K validation (100 HR images), transfer test
    z = raw / "DIV2K_valid_HR.zip"
    if not (work / "img" / "div2k").exists():
        subprocess.run(["aria2c", "-q", "-x", "8", "-s", "8", "-d", str(raw), "-o", z.name,
                        "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"], check=True)
        subprocess.run(["unzip", "-q", "-o", str(z), "-d", str(raw)], check=True)
        out = work / "img" / "div2k"
        out.mkdir(parents=True, exist_ok=True)
        for p in sorted((raw / "DIV2K_valid_HR").glob("*.png")):
            preprocess_image(p, out / p.name, SIZE)
    print("div2k", len(list((work / "img" / "div2k").glob("*.png"))), "ok", flush=True)


def dataset(work: Path, split: str):
    from .data import ImageFolderDataset, read_split

    if split == "div2k":
        files = sorted((work / "img" / "div2k").glob("*.png"))
    else:
        files = [work / "img" / split / (Path(e.name).stem + ".png")
                 for e in read_split(HERE / "splits" / f"coco_{split}.txt")]
    return ImageFolderDataset(files)


def make_lpips():
    """LPIPS (AlexNet) with its linear-layer weights loaded explicitly (the package's own loader fails under
    torch >= 2.6 because of the weights_only default)."""
    import inspect

    import lpips

    import torch

    net = lpips.LPIPS(net="alex", pretrained=False, verbose=False, pnet_rand=bool(os.environ.get("AFG_SMOKE")))
    path = Path(inspect.getfile(lpips.LPIPS)).parent / "weights" / "v0.1" / "alex.pth"
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
    return net


# ------------------------------------------------------------------------------------------ training
def gpu_jpeg(x, q: int):
    """Real JPEG for training. Default: PIL/libjpeg (the coder used in evaluation), images encoded in parallel
    threads. nvJPEG (AFG_NVJPEG=1) is faster but its output differs from libjpeg: training on it lowered
    libjpeg JPEG-50 bit accuracy for every design (design round, 20 Dec), so it is off by default."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from .attacks import jpeg
    if x.is_cuda and os.environ.get("AFG_NVJPEG") == "1":
        from torchvision.io import decode_jpeg, encode_jpeg
        u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8)
        enc = [e.cpu() for e in encode_jpeg(list(u8), quality=int(q))]  # decode_jpeg needs CPU byte tensors
        return torch.stack(decode_jpeg(enc, device=x.device)).float().div(255.0)
    xc = x.detach().cpu()
    global _JPEG_POOL
    if "_JPEG_POOL" not in globals():
        _JPEG_POOL = ThreadPoolExecutor(max_workers=int(os.environ.get("AFG_JPEG_THREADS", "4")))
    parts = list(_JPEG_POOL.map(lambda i: jpeg(xc[i:i + 1], q), range(xc.shape[0])))
    return torch.cat(parts).to(x.device)


def training_noise(xw, cover, rng, schedule: str = "uniform"):
    import torch
    import torch.nn.functional as F

    def ste(y):
        return xw + (y.to(xw.device) - xw).detach()

    pool = ["identity", "jpeg50", "jpeg_rand", "blur", "gauss", "dropout", "resize"]
    if schedule == "jpegheavy" and rng.random() < 0.5:  # half of the mini-batches: real JPEG, Q in [30, 90]
        name = "jpeg_rand"
    else:
        name = rng.choice(pool)
    if name == "identity":
        y = xw
    elif name == "jpeg50":
        y = ste(gpu_jpeg(xw, 50))
    elif name == "jpeg_rand":
        y = ste(gpu_jpeg(xw, rng.randint(30, 90)))
    elif name == "blur":
        s = rng.uniform(0.5, 1.5)
        t = torch.arange(5, dtype=xw.dtype, device=xw.device) - 2
        g = torch.exp(-(t ** 2) / (2 * s * s))
        g = g / g.sum()
        w = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
        y = F.conv2d(F.pad(xw, (2, 2, 2, 2), mode="reflect"), w, groups=3)
    elif name == "gauss":
        y = xw + 0.02 * torch.randn_like(xw)
    elif name == "dropout":
        mask = (torch.rand_like(xw[:, :1]) < 0.3).float()
        y = xw * (1 - mask) + cover * mask
    else:
        f = rng.uniform(0.5, 0.9)
        h = xw.shape[-1]
        y = F.interpolate(F.interpolate(xw, scale_factor=f, mode="bilinear", align_corners=False, antialias=True),
                          size=(h, h), mode="bilinear", align_corners=False)
    return y.clamp(0, 1), name


def cmd_train(a) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from .models import WMNet, project_to_psnr
    from .seed import set_seed, worker_init_fn

    work = Path(a.work)
    name = a.name or f"{a.mode}_s{a.seed}"
    out = work / "runs" / name
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    set_seed(a.seed, strict=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = WMNet(a.mode, BITS).to(dev)
    perc = make_lpips().to(dev).eval()
    for p in perc.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3)
    ds = dataset(work, "train")
    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                    worker_init_fn=worker_init_fn(a.seed), persistent_workers=a.workers > 0, pin_memory=True)
    rng = random.Random(a.seed)
    mg = torch.Generator().manual_seed(a.seed + 1)
    info = {"run": name, "mode": a.mode, "noise": a.noise, "seed": a.seed, "bits": BITS, "size": SIZE, "lambda_p": LAMBDA_P,
            "target_psnr": TARGET_PSNR, "params": net.total_params(), "epochs": []}
    start = 1
    ck = sorted((out / "ckpt").glob("epoch_*.pt"))
    if ck:  # auto-resume
        st = torch.load(ck[-1], map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng"])
        mg.set_state(st["mg"])
        info = st["info"]
        start = st["epoch"] + 1
    for ep in range(start, a.epochs + 1):
        net.train()
        t0, n, tot, acc = time.time(), 0, 0.0, 0.0
        for x in dl:
            x = x.to(dev, non_blocking=True)
            m = torch.randint(0, 2, (x.shape[0], BITS), generator=mg).float().to(dev)
            gstep = (ep - 1) * len(dl) + n
            # warm-up (identical for every mode): the fidelity target rises linearly from WARM_PSNR to 40 dB over
            # the first WARM_STEPS steps, and no distortion is applied during the first NOISE_FREE steps
            tp = TARGET_PSNR - (TARGET_PSNR - WARM_PSNR) * max(0.0, 1.0 - gstep / WARM_STEPS)
            xw = project_to_psnr(x, net.encoder.residual(x, m), tp)
            y = xw if gstep < NOISE_FREE else training_noise(xw, x, rng, a.noise)[0]
            logits = net.decoder(y)
            bce = F.binary_cross_entropy_with_logits(logits, m)
            loss = bce + (LAMBDA_P * perc(xw * 2 - 1, x * 2 - 1).mean() if LAMBDA_P else 0.0)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at epoch {ep} step {n}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            acc += float(((logits.detach() > 0).float() == m).float().mean())
            n += 1
            if n % 100 == 0:
                print(json.dumps({"epoch": ep, "step": n, "target_psnr": round(tp, 2), "loss": tot / n,
                                  "bitacc": acc / n}), flush=True)
            if a.max_steps and n >= a.max_steps:
                break
        rec = {"epoch": ep, "seconds": time.time() - t0, "steps": n, "loss": tot / n, "train_bitacc_noisy": acc / n,
               "alloc": net.encoder.allocation().tolist()}
        info["epochs"].append(rec)
        print(json.dumps(rec), flush=True)
        st = {"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "rng": rng.getstate(),
              "mg": mg.get_state(), "info": info, "mode": a.mode}
        torch.save(st, out / "ckpt" / f"epoch_{ep:03d}.pt")
        for old in sorted((out / "ckpt").glob("epoch_*.pt"))[:-1]:
            old.unlink()
        (out / "train_info.json").write_text(json.dumps(info, indent=1))
    final = sorted((out / "ckpt").glob("epoch_*.pt"))[-1]
    st = torch.load(final, map_location="cpu", weights_only=False)
    torch.save({"net": st["net"], "mode": a.mode, "epoch": st["epoch"]}, out / "final.pt")


# ---------------------------------------------------------------------------------------- evaluation
class Watermarker:
    def __init__(self, net, dev):
        self.net, self.dev = net.to(dev).eval(), dev

    def embed(self, x, bits):
        import torch

        from .models import project_to_psnr
        with torch.no_grad():
            x = x.to(self.dev)
            return project_to_psnr(x, self.net.encoder.residual(x, bits.to(self.dev)), TARGET_PSNR)

    def extract(self, y):
        import torch
        with torch.no_grad():
            return (self.net.decoder(y.to(self.dev)) > 0).float()


def cmd_eval(a) -> None:
    import torch

    from . import metrics as M
    from .attacks import ATTACKS, quantize_8bit
    from .models import WMNet

    work = Path(a.work)
    out = work / "runs" / a.run
    st = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = WMNet(st["mode"], BITS)
    net.load_state_dict(st["net"])
    wm = Watermarker(net, dev)
    perc = make_lpips().to(dev).eval()
    res = {"run": a.run, "mode": st["mode"], "epoch": st["epoch"], "params": net.total_params(),
           "alloc": net.encoder.allocation().tolist()}
    for split in a.splits.split(","):
        ds = dataset(work, split)
        rng = np.random.default_rng(10_000)
        msgs = torch.from_numpy(rng.integers(0, 2, size=(len(ds), BITS))).float()
        cover, marked = [], []
        for i in range(0, len(ds), 50):
            x = torch.stack([ds[j] for j in range(i, min(i + 50, len(ds)))])
            cover.append(x)
            marked.append(wm.embed(x, msgs[i:i + len(x)]).cpu())
        cover, marked = torch.cat(cover), torch.cat(marked)
        # matched PSNR after 8-bit quantisation: bisection on the residual strength (Paper I harness)
        def mp(s):
            return float(M.psnr_rgb(quantize_8bit(cover + s * (marked - cover)), cover).mean())
        lo, hi = 0.5, 2.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mp(mid) > TARGET_PSNR else (lo, mid)
        s = 0.5 * (lo + hi)
        xw = quantize_8bit(cover + s * (marked - cover))
        per = {"psnr": M.psnr_rgb(xw, cover).numpy(), "psnr_y": M.psnr_y(xw, cover).numpy(),
               "ssim": torch.cat([M.ssim(xw[i:i + 50], cover[i:i + 50]) for i in range(0, len(xw), 50)]).numpy()}
        with torch.no_grad():
            per["lpips"] = torch.cat([perc(xw[i:i + 50].to(dev) * 2 - 1, cover[i:i + 50].to(dev) * 2 - 1).flatten().cpu()
                                      for i in range(0, len(xw), 50)]).numpy()
        for att in EVAL_ATTACKS:
            accs = []
            for i in range(0, len(xw), 50):
                y = ATTACKS[att](xw[i:i + 50])
                accs.append(M.bit_accuracy(wm.extract(y).cpu(), msgs[i:i + 50]))
            per[f"bitacc_{att}"] = torch.cat(accs).numpy()
        np.savez_compressed(out / f"per_image_{split}.npz", **per)
        res[split] = {"strength": s, **{k: float(np.mean(v)) for k, v in per.items()}}
        print(split, json.dumps(res[split]), flush=True)
    (out / "eval.json").write_text(json.dumps(res, indent=1))


SWEEP_PSNR = (34.0, 36.0, 38.0, 40.0, 42.0, 44.0, 46.0, 48.0)
SWEEP_ATTACKS = ("clean", "jpeg90", "jpeg70", "jpeg50", "jpeg30", "webp50", "blur1", "resize05", "noise005", "median3")


def cmd_sweep(a) -> None:
    """Operating curves: residual strength set so that the mean RGB PSNR equals each value of SWEEP_PSNR; per
    image PSNR, SSIM, LPIPS and bit accuracy under SWEEP_ATTACKS. Used for comparisons at matched perceptual
    distortion (LPIPS) in addition to matched PSNR."""
    import torch

    from . import metrics as M
    from .attacks import ATTACKS, quantize_8bit
    from .models import WMNet

    work = Path(a.work)
    out = work / "runs" / a.run
    st = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = WMNet(st["mode"], BITS)
    net.load_state_dict(st["net"])
    wm = Watermarker(net, dev)
    perc = make_lpips().to(dev).eval()
    res = {"run": a.run, "mode": st["mode"], "points": {}}
    for split in a.splits.split(","):
        ds = dataset(work, split)
        n = min(len(ds), a.n)
        msgs = torch.from_numpy(np.random.default_rng(10_000).integers(0, 2, size=(len(ds), BITS))).float()[:n]
        cover = torch.stack([ds[j] for j in range(n)])
        marked = torch.cat([wm.embed(cover[i:i + 50], msgs[i:i + 50]).cpu() for i in range(0, n, 50)])
        pts = []
        for target in SWEEP_PSNR:
            def mp(s):
                return float(M.psnr_rgb(quantize_8bit(cover + s * (marked - cover)), cover).mean())
            lo, hi = 0.01, 8.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if mp(mid) > target else (lo, mid)
            s = 0.5 * (lo + hi)
            xw = quantize_8bit(cover + s * (marked - cover))
            per = {"psnr": M.psnr_rgb(xw, cover).numpy(),
                   "ssim": torch.cat([M.ssim(xw[i:i + 50], cover[i:i + 50]) for i in range(0, n, 50)]).numpy()}
            with torch.no_grad():
                per["lpips"] = torch.cat([perc(xw[i:i + 50].to(dev) * 2 - 1, cover[i:i + 50].to(dev) * 2 - 1)
                                          .flatten().cpu() for i in range(0, n, 50)]).numpy()
            for att in SWEEP_ATTACKS:
                per[f"bitacc_{att}"] = torch.cat([M.bit_accuracy(wm.extract(ATTACKS[att](xw[i:i + 50])).cpu(),
                                                                 msgs[i:i + 50]) for i in range(0, n, 50)]).numpy()
            np.savez_compressed(out / f"sweep_{split}_{int(target)}.npz", **per)
            pt = {"target_psnr": target, "strength": s, **{k: float(np.mean(v)) for k, v in per.items()}}
            pts.append(pt)
            print(split, json.dumps(pt), flush=True)
        res["points"][split] = pts
    (out / "sweep.json").write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "eval", "sweep"])
    ap.add_argument("--work", default=os.environ.get("WORK", "/workspace/w"))
    ap.add_argument("--mode", default="afg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default="")
    ap.add_argument("--run", default="")
    ap.add_argument("--splits", default="test,div2k")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--noise", default="uniform", choices=["uniform", "jpegheavy"])
    a = ap.parse_args()
    {"data": cmd_data, "train": cmd_train, "eval": cmd_eval, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
