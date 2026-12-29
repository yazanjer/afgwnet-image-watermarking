"""Grid analysis: every number in the manuscript comes from this script.

Fetches eval.json and per-image arrays from results/<mode>_s<seed>[suffix]/, writes
results/grid/summary.json, manuscript/tables/tab_*.tex and manuscript/figures/fig_jpeg_curve.(png|pdf).

Statistics: per configuration, mean +/- SD over seeds of the split means. Paired comparisons use the per-image
value averaged over the seeds of each configuration (n = images), two-sided Wilcoxon signed-rank test, Holm
correction within each family (one family per split and contrast).

Usage: python scripts/analysis.py [--suffix _e4] [--seeds-main 0,1,2,3,4] [--seeds-abl 0,1,2]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "grid"
TAB = ROOT / "manuscript" / "tables"
FIG = ROOT / "manuscript" / "figures"
FRAMES = {
    # original pre-specified framing: full AFG-WNet (with JND mask) is the proposed method
    "jnd": dict(configs=[("p1", "Paper I design"), ("afg", "AFG-WNet"), ("afg_nojnd", "w/o JND mask"),
                         ("afg_noalloc", "w/o allocation")],
                main=("p1", "afg"), prop="afg",
                contrasts=[("afg_vs_p1", "afg", "p1"), ("afg_vs_nojnd", "afg", "afg_nojnd"),
                           ("afg_vs_noalloc", "afg", "afg_noalloc")],
                abl=[("afg_vs_nojnd", "AFG-WNet $-$ w/o JND mask"), ("afg_vs_noalloc", "AFG-WNet $-$ w/o allocation")]),
    # revised framing: multi-scale allocation is the proposed method, JND mask an option
    "ms": dict(configs=[("p1", "Paper I design"), ("afg_nojnd", "AFG-WNet"), ("afg", "AFG-WNet-J"),
                        ("afg_noalloc", "AFG-WNet-J, level 3")],
               main=("p1", "afg_nojnd", "afg"), prop="afg_nojnd",
               contrasts=[("prop_vs_p1", "afg_nojnd", "p1"), ("jnd_vs_prop", "afg", "afg_nojnd"),
                          ("jnd_vs_noalloc", "afg", "afg_noalloc")],
               abl=[("jnd_vs_prop", "AFG-WNet-J $-$ AFG-WNet"), ("jnd_vs_noalloc", "AFG-WNet-J $-$ level 3 only")]),
}
FRAME = FRAMES["ms"]
CONFIGS = FRAME["configs"]
FIDELITY = [("psnr", "PSNR (dB)"), ("psnr_y", "PSNR-Y (dB)"), ("ssim", "SSIM"), ("lpips", "LPIPS")]
ATTACKS = [("bitacc_clean", "No attack"), ("bitacc_jpeg90", "JPEG Q90"), ("bitacc_jpeg70", "JPEG Q70"),
           ("bitacc_jpeg50", "JPEG Q50"), ("bitacc_jpeg30", "JPEG Q30"), ("bitacc_webp75", "WebP Q75"),
           ("bitacc_webp50", "WebP Q50"), ("bitacc_blur1", "Blur σ=1"), ("bitacc_blur2", "Blur σ=2"),
           ("bitacc_noise002", "Noise σ=0.02"), ("bitacc_noise005", "Noise σ=0.05"),
           ("bitacc_median3", "Median 3×3"), ("bitacc_resize075", "Resize 0.75"), ("bitacc_resize05", "Resize 0.5"),
           ("bitacc_bright12", "Brightness 1.2"), ("bitacc_contrast08", "Contrast 0.8"),
           ("bitacc_erase10", "Erase 10 %"), ("bitacc_crop09", "Crop 0.9"), ("bitacc_crop075", "Crop 0.75"),
           ("bitacc_rotate10", "Rotation 10°")]
METRICS = FIDELITY + ATTACKS


def read_result(run, path):
    return (ROOT / "results" / run / path).read_bytes()


def load(mode, seeds, suffix, split):
    runs = {}
    for s in seeds:
        name = f"{mode}_s{s}{suffix}"
        try:
            ev = json.loads(read_result(name, "eval.json"))
            pi = np.load(io.BytesIO(read_result(name, f"per_image_{split}.npz")))
        except FileNotFoundError:
            print("missing", name, split)
            continue
        runs[s] = (ev, {k: pi[k] for k in pi.files})
    return runs


FAIL_ACC = 0.90


def final_train_acc(name):
    try:
        info = json.loads(read_result(name, "train_info.json"))
    except FileNotFoundError:
        return None
    return float(info["epochs"][-1]["train_bitacc_noisy"])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fmt(v, k):
    if k.startswith("psnr"):
        return f"{v:.2f}"
    if k == "lpips":
        return f"{v:.4f}"
    return f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--seeds-main", default="0,1,2,3,4")
    ap.add_argument("--seeds-abl", default="0,1,2")
    ap.add_argument("--frame", default="ms", choices=sorted(FRAMES))
    ap.add_argument("--restarts", default="afg_nojnd:3=13,afg_noalloc:2=12,afg:1=11,afg:2=12,afg:4=14",
                    help="pre-declared convergence rule: a run whose final-epoch training bit accuracy is below "
                         "FAIL_ACC is retrained once with seed+10; mode:seed=newseed, '' to disable")
    a = ap.parse_args()
    sm = [int(x) for x in a.seeds_main.split(",")]
    sa = [int(x) for x in a.seeds_abl.split(",")]
    global FRAME, CONFIGS
    FRAME = FRAMES[a.frame]
    CONFIGS = FRAME["configs"]
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    summary = {"suffix": a.suffix, "frame": a.frame, "fail_acc": FAIL_ACC, "splits": {}}
    repl = {}
    for item in filter(None, a.restarts.split(",")):
        ms_, new = item.split("=")
        m_, old = ms_.split(":")
        repl.setdefault(m_, {})[int(old)] = int(new)
    # convergence audit from the training logs of every original seed (training data only)
    audit = {}
    for mode, _ in CONFIGS:
        seeds = sm if mode in FRAME["main"] else sa
        rows = []
        for s_ in seeds:
            acc = final_train_acc(f"{mode}_s{s_}{a.suffix}")
            row = {"seed": s_, "train_acc": acc, "failed": acc is not None and acc < FAIL_ACC}
            if s_ in repl.get(mode, {}):
                ns = repl[mode][s_]
                row["restart_seed"] = ns
                row["restart_train_acc"] = final_train_acc(f"{mode}_s{ns}{a.suffix}")
            rows.append(row)
        audit[mode] = {"runs": rows, "n_failed": sum(r["failed"] for r in rows), "n": len(rows),
                       "n_restart_failed": sum(1 for r in rows if r.get("restart_train_acc") is not None
                                               and r["restart_train_acc"] < FAIL_ACC)}
        bad = [r["seed"] for r in rows if r["failed"] and "restart_seed" not in r]
        if bad:
            print("WARNING: failed runs without a declared restart:", mode, bad)
    summary["convergence"] = audit
    for split in ("test", "div2k"):
        S = {}
        per_img = {}
        for mode, _ in CONFIGS:
            seeds0 = sm if mode in FRAME["main"] else sa
            runs = load(mode, [repl.get(mode, {}).get(x, x) for x in seeds0], a.suffix, split)
            if not runs:
                continue
            seeds = sorted(runs)
            S[mode] = {"seeds": seeds, "params": runs[seeds[0]][0].get("params"),
                       "strength": [runs[s][0][split]["strength"] for s in seeds]}
            per_img[mode] = {}
            for k, _ in METRICS:
                vals = [float(np.mean(runs[s][1][k])) for s in seeds]
                S[mode][k] = {"per_seed": vals, "mean": float(np.mean(vals)),
                              "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
                per_img[mode][k] = np.mean([runs[s][1][k] for s in seeds], axis=0)
        # paired contrasts
        P = {}
        for name, x, y in FRAME["contrasts"]:
            if x not in per_img or y not in per_img:
                continue
            rows = []
            for k, _ in METRICS:
                d = per_img[x][k] - per_img[y][k]
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                rows.append({"metric": k, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
                             "frac_x_better": float(np.mean(d < 0) if k == "lpips" else np.mean(d > 0)), "p": p})
            for r, q in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = float(q)
            P[name] = rows
        summary["splits"][split] = {"configs": S, "paired": P}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    write_tables(summary)
    plot_jpeg(summary)
    print(json.dumps({sp: {m: {k: round(v[k]["mean"], 4) for k in ("lpips", "ssim", "psnr_y", "bitacc_jpeg50")}
                           for m, v in d["configs"].items()} for sp, d in summary["splits"].items()}, indent=1))


def write_tables(summary):
    T = summary["splits"]["test"]
    cfg = [m for m, _ in CONFIGS if m in T["configs"]]
    lab = dict(CONFIGS)
    # main table: metric rows x configuration columns, mean +/- SD over seeds
    lines = [r"\begin{tabular}{l" + "c" * len(cfg) + "}", r"\toprule",
             "Metric & " + " & ".join(lab[m] for m in cfg) + r" \\", r"\midrule"]
    for k, name in METRICS:
        if k == "bitacc_clean":
            lines.append(r"\midrule")
        cells = [f"{fmt(T['configs'][m][k]['mean'], k)} $\\pm$ {fmt(T['configs'][m][k]['sd'], k)}" for m in cfg]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_main.tex").write_text("% generated by scripts/analysis.py\n" + "\n".join(lines) + "\n")
    # paired table: AFG-WNet minus Paper I design, test and DIV2K
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Metric & $\Delta$ test & share test & $p_{\mathrm{Holm}}$ test & $\Delta$ DIV2K & share DIV2K & $p_{\mathrm{Holm}}$ DIV2K \\",
             r"\midrule"]
    c0 = FRAME["contrasts"][0][0]
    PT = {r["metric"]: r for r in T["paired"].get(c0, [])}
    PD = {r["metric"]: r for r in summary["splits"]["div2k"]["paired"].get(c0, [])}
    for k, name in METRICS:
        if k == "psnr" or k not in PT:
            continue
        def c(r):
            if r is None:
                return ["--"] * 3
            sc = 100 if k.startswith("bitacc") else 1
            d = r["mean_diff"] * sc
            ds = f"{d:+.4f}" if k in ("lpips", "ssim") else f"{d:+.2f}"
            return [ds, f"{100 * r['frac_x_better']:.0f} %", sci(r["p_holm"])]
        lines.append(f"{name} & " + " & ".join(c(PT.get(k)) + c(PD.get(k))) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_paired.tex").write_text("% generated by scripts/analysis.py\n" + "\n".join(lines) + "\n")
    # ablation table
    keys = ["psnr_y", "ssim", "lpips", "bitacc_clean", "bitacc_jpeg50", "bitacc_webp50", "bitacc_resize05"]
    names = dict(METRICS)
    lines = [r"\begin{tabular}{l" + "c" * (len(keys) + 1) + "}", r"\toprule",
             "Configuration & " + " & ".join(names[k] for k in keys) + r" & Stalled runs \\", r"\midrule"]
    CV = summary.get("convergence", {})
    for m in cfg:
        st = f"{CV[m]['n_failed']}/{CV[m]['n']}" if m in CV else "--"
        lines.append(lab[m] + " & " + " & ".join(fmt(T["configs"][m][k]["mean"], k) for k in keys) + f" & {st}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_ablation.tex").write_text("% generated by scripts/analysis.py\n" + "\n".join(lines) + "\n")
    # ablation contrasts (LPIPS and JPEG Q50)
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Contrast & $\Delta$ LPIPS & $p_{\mathrm{Holm}}$ & $\Delta$ JPEG Q50 (pp) & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for name, title in FRAME["abl"]:
        R = {r["metric"]: r for r in T["paired"].get(name, [])}
        if not R:
            continue
        lines.append(f"{title} & {R['lpips']['mean_diff']:+.4f} & {sci(R['lpips']['p_holm'])} & "
                     f"{100 * R['bitacc_jpeg50']['mean_diff']:+.2f} & {sci(R['bitacc_jpeg50']['p_holm'])} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_ablation_paired.tex").write_text("% generated by scripts/analysis.py\n" + "\n".join(lines) + "\n")


def sci(p):
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    if p < 1e-10:
        return "<10" + "-10".translate(sup)
    if p >= 0.001:
        return f"{p:.3f}"
    mant, ex = f"{p:.1e}".split("e")
    return f"{mant}×10" + str(int(ex)).translate(sup)


def plot_jpeg(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    qs = [("bitacc_clean", 100), ("bitacc_jpeg90", 90), ("bitacc_jpeg70", 70), ("bitacc_jpeg50", 50),
          ("bitacc_jpeg30", 30)]
    col = {"p1": "#4d4d4d", "afg": "#2b6a99", "afg_nojnd": "#b07c2a", "afg_noalloc": "#7a9a5b"}
    if FRAME["prop"] == "afg_nojnd":
        col["afg"], col["afg_nojnd"] = col["afg_nojnd"], col["afg"]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, split, title in zip(axes, ("test", "div2k"), ("MS-COCO test", "DIV2K")):
        C = summary["splits"][split]["configs"]
        for m, lab in CONFIGS:
            if m not in C:
                continue
            x = [q for _, q in qs]
            y = np.array([C[m][k]["mean"] for k, _ in qs])
            lo = np.array([min(C[m][k]["per_seed"]) for k, _ in qs])
            hi = np.array([max(C[m][k]["per_seed"]) for k, _ in qs])
            ax.plot(x, y, "-o", ms=2.5, lw=1, color=col[m], label=lab)
            ax.fill_between(x, lo, hi, color=col[m], alpha=0.15, lw=0)
        ax.set_title(title, fontsize=8)
        ax.invert_xaxis()
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Bit accuracy")
    fig.supxlabel("JPEG quality (100 = no attack)", fontsize=8)
    axes[0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_jpeg_curve.png", dpi=300)
    fig.savefig(FIG / "fig_jpeg_curve.pdf")


if __name__ == "__main__":
    main()
