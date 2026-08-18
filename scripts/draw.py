from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PROJECT_ROOT = Path(r"D:\Code\cs336-assignment1-basics")
OUTPUTS = PROJECT_ROOT / "outputs"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
CONTEXT_LENGTH = 256
MAIN_BATCH = 128
MAIN_CKPT_STEPS = (5000, 10000)
DPI = 300
TAG_TRAIN = "metrics/train_loss"
TAG_VAL = "metrics/val_loss"
EMA_ALPHA = 0.1

BATCH_LINESTYLE = {16: "-", 32: "--", 64: "-.", 128: ":"}
ABLATION_LABELS = {
    "layer_norm": "no LayerNorm (lr=3e-3)",
    "layer_norm_low_lr": "no LayerNorm (lr=3e-4)",
    "pre_norm": "post-norm",
    "rope": "no RoPE",
    "swiglu": "SiLU (no SwiGLU)",
}
BASELINE_SCAN = "batch_lr_scan/batch_lr_scan_128_0_0030_*/tensorboard"


# ---------------- SummaryReader:已验证的读取模式 ----------------
class SummaryReader:
    """包装 EventAccumulator;.scalars 返回 step/tag/value 三列 DataFrame。"""

    def __init__(self, tb_dir):
        self._acc = EventAccumulator(str(tb_dir))
        self._acc.Reload()
        self._scalars = None

    @property
    def scalars(self):
        if self._scalars is None:
            rows = []
            for tag in self._acc.Tags().get("scalars", []):
                for ev in self._acc.Scalars(tag):
                    rows.append({"step": ev.step, "tag": tag, "value": ev.value})
            self._scalars = pd.DataFrame(rows, columns=["step", "tag", "value"])
        return self._scalars


# ---------------- 目录名 -> 超参 ----------------
def _lr(int_part, frac_part):
    # "0_0001" -> 0.0001, "1_0000" -> 1.0
    return int(int_part) + int(frac_part) / 10 ** len(frac_part)


def _parse_numeric_suffix(parts, start):
    """parts[start:start+9]: batch / lr_int / lr_frac / 6 段时间戳。"""
    if len(parts) - start != 9:
        return None
    batch, il, fl = parts[start], parts[start + 1], parts[start + 2]
    return {"batch": int(batch), "lr": _lr(il, fl)}


def parse_scan(name):
    p = name.split("_")
    return _parse_numeric_suffix(p, 3) if p[:3] == ["batch", "lr", "scan"] else None


def parse_divergence(name):
    p = name.split("_")
    return _parse_numeric_suffix(p, 1) if p[0] == "divergence" else None


def parse_ablation(name):
    p = name.split("_")
    meta = _parse_numeric_suffix(p, len(p) - 9)
    if meta is None or p[0] != "ablation":
        return None
    meta["variant"] = "_".join(p[1:len(p) - 9])  # layer_norm / pre_norm / rope / swiglu ...
    return meta


def parse_main(name):
    p = name.split("_")
    if len(p) == 9 and p[:3] == ["owt", "main", "experiment"]:
        return {"batch": MAIN_BATCH}
    return None


# ---------------- 读取 ----------------
def load_group(tb_pattern, parse_fn, group_name):
    """glob 一组 run 的 tensorboard 目录,读 scalars 并附上超参 / 总 token 列。"""
    frames = []
    for tb_dir in sorted(OUTPUTS.glob(tb_pattern)):
        run_dir = tb_dir.parent
        meta = parse_fn(run_dir.name)
        if meta is None:
            print(f"[skip] 无法解析目录名: {run_dir.name}")
            continue
        df = SummaryReader(tb_dir).scalars
        for k, v in meta.items():
            df[k] = v
        df["tokens"] = df["step"] * meta["batch"] * CONTEXT_LENGTH  # 公平对比的横轴
        df["run"] = run_dir.name
        frames.append(df)
        print(f"[load] {group_name}: {meta}  rows={len(df)}  <- {run_dir.name}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------- 工具 ----------------
def tag_df(df, tag):
    return df[df["tag"] == tag].copy()


def mask_finite(df):
    """掩掉非有限值(消融 layer_norm 组 train 冲到 6.8e32、val 全 NaN)。"""
    vals = df["value"].astype(float)
    return df[np.isfinite(vals.to_numpy())]


def ema(series, alpha=EMA_ALPHA):
    return series.ewm(alpha=alpha, adjust=False).mean()


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig ] {FIG_DIR / name}")


def summarize(df, group):
    va = mask_finite(tag_df(df, TAG_VAL))
    if va.empty:
        return
    print(f"-- {group}: 各组最小 val loss --")
    for run, g in va.groupby("run"):
        best = g.loc[g["value"].idxmin()]
        print(f"  {run}: min val loss={best['value']:.4f} @ step {int(best['step'])}")


# ---------------- 绘图 ----------------
def plot_main(df):
    tr = tag_df(df, TAG_TRAIN).sort_values("step")
    va = tag_df(df, TAG_VAL).sort_values("step")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(tr["step"], tr["value"], color="tab:blue", alpha=0.2, lw=0.8,
            label="train loss")
    ax.plot(tr["step"], ema(tr["value"]), color="tab:blue", lw=1.6,
            label="train loss (EMA)")
    ax.plot(va["step"], va["value"], color="tab:red", lw=1.8, label="val loss")
    ymax = ax.get_ylim()[1]
    for s in MAIN_CKPT_STEPS:
        ax.axvline(s, color="gray", ls="--", lw=1.0, alpha=0.8)
        ax.text(s, ymax, f" ckpt {s}", rotation=90, ha="left", va="top",
                color="dimgray", fontsize=9)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Main experiment (OWT, batch=128, ctx=256, lr=3e-3, vocab=32k)")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fig_main_experiment.png")


def lr_colors(lrs):
    """给每个 lr 一个固定颜色(从低到高映射 viridis 色阶),图例稳定易读。"""
    lrs = sorted(lrs)
    cmap = plt.get_cmap("viridis")
    n = len(lrs)
    return {lr: cmap(0.15 + 0.70 * i / max(n - 1, 1)) for i, lr in enumerate(lrs)}


def plot_scan(df, tag, fname, title):
    """按 batch 分面(每面板 5 条 lr 曲线);val 用 log-y 并标出每线最优点。"""
    d = mask_finite(tag_df(df, tag))
    if d.empty:
        print(f"[skip] {fname}: 无有效数据")
        return
    is_val = tag == TAG_VAL
    lrs = sorted(d["lr"].unique())
    batches = sorted(d["batch"].unique())
    colors = lr_colors(lrs)
    ncols = 2
    nrows = int(np.ceil(len(batches) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, nrows * 3.8),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, batch in zip(axes, batches):
        sub = d[d["batch"] == batch].sort_values("step")
        for lr, g in sub.groupby("lr"):
            y = ema(g["value"]) if tag == TAG_TRAIN else g["value"]
            ax.plot(g["tokens"] / 1e8, y, color=colors[lr], lw=1.5,
                    label=f"lr={lr:g}")
            if is_val:
                k = g["value"].idxmin()
                ax.plot(g.loc[k, "tokens"] / 1e8, g.loc[k, "value"],
                        marker="o", ms=4.5, color=colors[lr], mec="white",
                        mew=0.6, zorder=3)
        ax.set_title(f"batch={batch}")
        ax.grid(alpha=0.3, which="both")
    if is_val:
        for ax in axes:
            ax.set_yscale("log")
    for ax in axes[len(batches):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=colors[lr], lw=1.5, label=f"lr={lr:g}")
               for lr in lrs]
    fig.legend(handles=handles, title="learning rate", loc="center right")
    fig.supxlabel("tokens (×1e8)")
    fig.supylabel("val loss (log)" if is_val else "train loss (EMA)")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 0.86, 0.96))
    save(fig, fname)


def plot_scan_heatmap(df):
    """batch×lr 的 min val loss 热力图:2D 网格扫描的'结论图'。"""
    va = mask_finite(tag_df(df, TAG_VAL))
    if va.empty:
        print("[skip] fig_batch_lr_scan_heatmap.png: 无有效数据")
        return
    recs = [{"batch": b, "lr": lr, "min_val": g["value"].min()}
            for (b, lr), g in va.groupby(["batch", "lr"])]
    pivot = pd.DataFrame(recs).pivot(index="batch", columns="lr", values="min_val")
    batches = sorted(pivot.index)
    lrs = sorted(pivot.columns)
    Z = pivot.loc[batches, lrs].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    im = ax.imshow(Z, aspect="auto", cmap="viridis_r", origin="lower")
    fig.colorbar(im, ax=ax).set_label("min val loss")
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f"{lr:g}" for lr in lrs])
    ax.set_yticks(range(len(batches)))
    ax.set_yticklabels([str(b) for b in batches])
    ax.set_xlabel("learning rate")
    ax.set_ylabel("batch size")

    i_min, j_min = np.unravel_index(np.nanargmin(Z), Z.shape)
    for i in range(len(batches)):
        for j in range(len(lrs)):
            v = Z[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "div", ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec="none", alpha=0.65))
    ax.add_patch(Rectangle((j_min - 0.5, i_min - 0.5), 1, 1,
                           fill=False, edgecolor="red", lw=2.2))
    ax.set_title("LR × batch scan — min val loss (red box = global best)")
    save(fig, "fig_batch_lr_scan_heatmap.png")


def plot_divergence(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, tag, ylab in [(axes[0], TAG_TRAIN, "train loss (EMA)"),
                          (axes[1], TAG_VAL, "val loss")]:
        for lr, g in sorted(df.groupby("lr")):
            g = g[g["tag"] == tag].sort_values("step")
            y = ema(g["value"]) if tag == TAG_TRAIN else g["value"].astype(float)
            y = y.to_numpy()
            x = (g["tokens"] / 1e8).to_numpy()
            keep = np.isfinite(y) & (y > 0)  # log 坐标,顺带掩掉发散后的 inf/nan
            if not keep.any():
                continue
            ax.plot(x[keep], y[keep], lw=1.6, label=f"lr={lr:g}")
        ax.set_yscale("log")
        ax.set_xlabel("tokens (×1e8)")
        ax.set_ylabel(ylab)
        ax.legend(title="learning rate")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_title("Divergence test — train loss (TinyStories, batch=128, ctx=256)")
    axes[1].set_title("Divergence test — val loss")
    fig.tight_layout()
    save(fig, "fig_divergence.png")


def plot_ablation(df):
    base = mask_finite(tag_df(load_group(BASELINE_SCAN, parse_scan, "baseline"), TAG_VAL))
    d = mask_finite(tag_df(df, TAG_VAL))
    fig, ax = plt.subplots(figsize=(9.5, 6))
    if not base.empty:
        g = base.sort_values("step")
        ax.plot(g["tokens"] / 1e8, g["value"], color="black", lw=2.4,
                label="baseline (default)")
    for i, (variant, g) in enumerate(d.groupby("variant", sort=False)):
        g = g.sort_values("step")
        ax.plot(g["tokens"] / 1e8, g["value"], color=f"C{i}", lw=1.6,
                label=ABLATION_LABELS.get(variant, variant))
    ax.set_xlabel("tokens (×1e8)")
    ax.set_ylabel("val loss")
    ax.set_title("Ablation vs baseline (TinyStories, batch=128, ctx=256, lr=3e-3)")
    ax.legend(title="ablation")
    ax.grid(alpha=0.3)
    save(fig, "fig_ablation.png")


# ---------------- 入口 ----------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("1) 主实验")
    main_df = load_group("owt_main_experiment_*/tensorboard", parse_main, "main")
    if not main_df.empty:
        plot_main(main_df)
        summarize(main_df, "main")

    print("=" * 70)
    print("2) LR×batch 扫描")
    scan_df = load_group("batch_lr_scan/batch_lr_scan_*/tensorboard", parse_scan, "scan")
    if not scan_df.empty:
        plot_scan(scan_df, TAG_VAL, "fig_batch_lr_scan_val.png",
                  "LR × batch scan — val loss (token-aligned)")
        plot_scan(scan_df, TAG_TRAIN, "fig_batch_lr_scan_train_ema.png",
                  "LR × batch scan — train loss EMA (token-aligned)")
        plot_scan_heatmap(scan_df)
        summarize(scan_df, "scan")

    print("=" * 70)
    print("3) 发散测试")
    div_df = load_group("divergence/divergence_*/tensorboard", parse_divergence, "divergence")
    if not div_df.empty:
        plot_divergence(div_df)
        summarize(div_df, "divergence")

    print("=" * 70)
    print("4) 消融")
    abl_df = load_group("ablation/ablation_*/tensorboard", parse_ablation, "ablation")
    if not abl_df.empty:
        plot_ablation(abl_df)
        summarize(abl_df, "ablation")

    print("=" * 70)
    print("完成。图片输出目录:", FIG_DIR)


if __name__ == "__main__":
    main()
