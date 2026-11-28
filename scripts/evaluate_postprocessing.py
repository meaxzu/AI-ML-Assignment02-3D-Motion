import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p1_2_post_processing import (
    create_height_corrected_target, temporal_smoothing,
    create_height_corrected_target_smooth, interpolate_low_visibility,
    normalize_bone_lengths, estimate_root_motion, fix_ground_penetration,
    restore_jump_height, restore_lateral_position, flatten_grounded_feet,
)

NAME = "Pop_Off"
FPS = 30
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "output", "evaluation")
os.makedirs(OUT, exist_ok=True)

C_RAW, C_PROV, C_REF, C_ALT = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 1.8,
    "figure.dpi": 150, "savefig.bbox": "tight",
})

EVAL_JOINTS = [15, 16, 27, 28, 31, 32]
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
            (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]


def jitter(s):
    acc = np.linalg.norm(s[2:] - 2 * s[1:-1] + s[:-2], axis=2)
    return acc[:, EVAL_JOINTS].mean() * 1000


def bone_cv(s):
    cvs = []
    for a, b in BONES:
        L = np.linalg.norm(s[:, a] - s[:, b], axis=1)
        cvs.append(L.std() / L.mean())
    return np.mean(cvs) * 100


def hip_y(s):
    return (s[:, 23, 1] + s[:, 24, 1]) / 2


def ground_metrics(s):
    pop = np.abs(np.diff(hip_y(s))) * 100
    foot = np.min(s[:, 29:33, 1], axis=1)
    return pop.max(), pop.mean(), np.mean(foot < -0.01) * 100, max(0.0, -foot.min()) * 100


def foot_skating(s):
    v = []
    for j in (31, 32):
        on = s[1:, j, 1] < 0.03
        sp = np.linalg.norm(np.diff(s[:, j, [0, 2]], axis=0), axis=1) * FPS
        v.append(sp[on].mean())
    return np.mean(v) * 100


def toe_drop(s):
    v = []
    for h, j in ((29, 31), (30, 32)):
        on = np.minimum(s[:, h, 1], s[:, j, 1]) < 0.03
        v.append(np.median(s[on, h, 1] - s[on, j, 1]))
    return np.mean(v) * 100


def jump_rise(s, k_peak, k_jump):
    hip = hip_y(s)
    return (hip[k_peak] - np.median(hip[k_jump - 40:k_jump - 10])) * 100


def body_motion(s, ref):
    hip = (s[:, 23] + s[:, 24]) / 2
    path = np.linalg.norm(np.diff(hip[:, [0, 2]], axis=0), axis=1).sum()
    c = np.corrcoef(hip[:, 0], ref)[0, 1] if hip[:, 0].std() > 1e-6 else np.nan
    return path, c


def main():
    raw = np.load(os.path.join(PROC, f"{NAME}_raw.npy"))
    vis = np.load(os.path.join(PROC, f"{NAME}_vis.npy"))
    img2d = np.load(os.path.join(PROC, f"{NAME}_image2d.npy"))
    T = len(raw)
    t = np.arange(T) / FPS

    sm = temporal_smoothing(raw)
    bn = normalize_bone_lengths(sm)
    e = create_height_corrected_target_smooth(sm)
    f = create_height_corrected_target_smooth(bn)
    ff = create_height_corrected_target_smooth(flatten_grounded_feet(f))
    g = restore_jump_height(ff, img2d)
    h = restore_lateral_position(g, img2d)

    variants = {
        "A. Raw": raw,
        "B. Provided (per-frame ground + clamp)": create_height_corrected_target(raw),
        "C. B + joint smoothing": create_height_corrected_target(sm),
        "D. Smoothing + smoothed ground": create_height_corrected_target_smooth(sm, max_rise=None),
        "E. Smoothing + jump-aware ground": e,
        "F. E + bone-length normalization": f,
        "F2. F + grounded-foot flattening": ff,
        "G. F2 + 2D jump height": g,
        "H. G + 2D lateral position": h,
        "I. Final (H + penetration fix)": fix_ground_penetration(h),
        "R1. E + visibility interpolation (rejected)": create_height_corrected_target_smooth(
            temporal_smoothing(interpolate_low_visibility(raw, vis))),
        "R2. G + foot-contact root motion (rejected)": fix_ground_penetration(estimate_root_motion(g)),
    }

    k_jump = int(np.argmin(hip_y(variants["B. Provided (per-frame ground + clamp)"])))
    pel2d = (img2d[:, 23] + img2d[:, 24]) / 2
    sc = np.min([np.linalg.norm(f[:, a] - f[:, b], axis=1) /
                 np.linalg.norm(img2d[:, a] - img2d[:, b], axis=1)
                 for a, b in [(23, 25), (24, 26), (25, 27), (26, 28)]], axis=0)
    k_peak = k_jump - 10 + int(np.argmin(pel2d[k_jump - 10:k_jump + 11, 1]))
    ref_rise = (np.median(pel2d[k_jump - 40:k_jump - 10, 1]) - pel2d[k_peak, 1]) \
        * np.median(sc[k_jump - 6:k_jump + 7]) * 100
    print(f"2D image reference: pelvis rises {ref_rise:.1f} cm at the jump peak ({k_peak / FPS:.2f} s)\n")

    pel_x2d = (img2d[:, 23, 0] + img2d[:, 24, 0]) / 2
    rows = []
    for name, s in variants.items():
        r = {"method": name, "jitter (mm/frame^2)": jitter(s), "bone length CV (%)": bone_cv(s)}
        if name.startswith("A"):
            r.update({"max vertical pop (cm)": np.nan, "foot below ground >1cm (%)": np.nan,
                      "max penetration (cm)": np.nan, "foot skating (cm/s)": np.nan,
                      "jump pelvis rise (cm)": np.nan, "toe below heel on floor (cm)": np.nan, "body path (m)": np.nan,
                      "corr. with video x": np.nan})
        else:
            mx, mn, pen, depth = ground_metrics(s)
            r.update({"max vertical pop (cm)": mx, "foot below ground >1cm (%)": pen,
                      "max penetration (cm)": depth, "foot skating (cm/s)": foot_skating(s),
                      "jump pelvis rise (cm)": jump_rise(s, k_peak, k_jump),
                      "toe below heel on floor (cm)": toe_drop(s)})
            path, c = body_motion(s, pel_x2d)
            r.update({"body path (m)": path, "corr. with video x": c})
        rows.append(r)
    table = pd.DataFrame(rows).round(2)
    table.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    print(table.to_string(index=False))

    prov = variants["B. Provided (per-frame ground + clamp)"]
    final = variants["I. Final (H + penetration fix)"]


    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, hip_y(prov), color=C_PROV, label="Provided (per-frame ground)")
    ax.plot(t, hip_y(final), color=C_REF, label="Refined (final)")
    k = int(np.argmin(hip_y(prov)))
    drop = (hip_y(prov)[k - 10:k].max() - hip_y(prov)[k]) * 100
    ax.annotate(f"real jump (10 s): provided method\npulls the body {drop:.0f} cm down",
                xy=(t[k], hip_y(prov)[k]), xytext=(t[k] + 0.6, 0.45),
                color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pelvis height (m)")
    ax.set_title("Pelvis height: per-frame grounding vs. refined", loc="left", color=INK)
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(OUT, "fig1_vertical_pop.png"))
    plt.close(fig)


    a, b = int(12.0 * FPS), int(14.5 * FPS)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t[a:b], raw[a:b, 16, 1], color=C_RAW, label="Raw")
    ax.plot(t[a:b], sm[a:b, 16, 1], color=C_REF, label="Smoothed (Savitzky-Golay, 9 frames)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("right wrist height (m)")
    ax.set_title("Frame-to-frame jitter, 12.0-14.5 s", loc="left", color=INK)
    ax.legend(loc="best")
    fig.savefig(os.path.join(OUT, "fig2_wrist_jitter.png"))
    plt.close(fig)


    ws = [5, 7, 9, 11, 13, 15]
    jit = [jitter(temporal_smoothing(raw, w)) for w in ws]
    dev = [np.linalg.norm(temporal_smoothing(raw, w) - raw, axis=2).mean() * 1000 for w in ws]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(dev, jit, color=C_REF, marker="o", markersize=7)
    for w, x, y in zip(ws, dev, jit):
        ax.annotate(f"{w}", (x, y), xytext=(6, 4), textcoords="offset points", color=INK, fontsize=10,
                    fontweight="bold" if w == 9 else "normal")
    ax.axhline(jitter(raw), color=C_RAW, lw=1.2, ls="--")
    ax.text(dev[-1], jitter(raw) - 2.5, "raw jitter", color=INK2, ha="right", fontsize=10)
    ax.set_xlabel("mean deviation from raw (mm)")
    ax.set_ylabel("jitter (mm/frame²)")
    ax.set_title("Smoothing window (frames): noise vs. fidelity", loc="left", color=INK)
    ax.set_ylim(0, jitter(raw) * 1.15)
    fig.savefig(os.path.join(OUT, "fig3_window_tradeoff.png"))
    plt.close(fig)


    itp = interpolate_low_visibility(raw, vis)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, np.linalg.norm(raw[:, 14] - raw[:, 16], axis=1) * 100, color=C_RAW, label="Raw")
    ax.plot(t, np.linalg.norm(itp[:, 14] - itp[:, 16], axis=1) * 100, color=C_ALT,
            label="Visibility interpolation")
    low = (vis[:, 14] < 0.5) | (vis[:, 16] < 0.5)
    ax.fill_between(t, 0, 1, where=low, transform=ax.get_xaxis_transform(),
                    color="#bbbbbb", alpha=0.35, lw=0, label="elbow or wrist visibility < 0.5")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("right forearm length (cm)")
    ax.set_title("Visibility interpolation breaks bone length (rejected)", loc="left", color=INK)
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(OUT, "fig4_interp_bone_length.png"))
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, np.linalg.norm(sm[:, 12] - sm[:, 14], axis=1) * 100, color=C_RAW,
            label="Before (smoothed only)")
    ax.plot(t, np.linalg.norm(final[:, 12] - final[:, 14], axis=1) * 100, color=C_REF,
            label="After bone-length normalization")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("right upper-arm length (cm)")
    ax.set_title("Depth error changes limb length every frame", loc="left", color=INK)
    ax.set_ylim(5, 40)
    ax.legend(loc="upper center", ncol=2)
    fig.savefig(os.path.join(OUT, "fig5_bone_length.png"))
    plt.close(fig)


    kk = int(np.argmin(hip_y(prov)))
    frames = list(range(kk - 4, kk + 5, 2))
    fig, axs = plt.subplots(2, len(frames), figsize=(11, 5.2), sharey=True)
    for row, (seq, name, col) in enumerate([(prov, "Provided", C_PROV), (final, "Refined", C_REF)]):
        for i, fr in enumerate(frames):
            ax = axs[row, i]
            p = seq[fr] * np.array([-1, 1, 1])
            p[:, 0] -= (p[23, 0] + p[24, 0]) / 2
            for a2, b2 in SKELETON:
                ax.plot([p[a2, 0], p[b2, 0]], [p[a2, 1], p[b2, 1]], color=col, lw=2)
            ax.plot(p[0, 0], p[0, 1], "o", color=col, ms=4)
            ax.axhline(0, color="#999999", lw=1)
            ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.1, 1.75); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(f"{fr / FPS:.2f} s", fontsize=10, color=INK)
        axs[row, 0].set_ylabel(name, fontsize=11, color=INK)
    fig.suptitle("Jump at 10 s: provided method pulls the body down; refined lifts the body and both feet leave the floor",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(os.path.join(OUT, "fig6_jump_frames.png"))
    plt.close(fig)


    a, b = int(12.9 * FPS), int(13.5 * FPS)
    fig, axs = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for ax, (seq, name, col) in zip(axs, [(raw, "Raw", C_RAW), (sm, "Smoothed", C_REF)]):
        w = seq[a:b, 16] * np.array([-1, 1, 1])
        ax.plot(w[:, 0], w[:, 1], "-o", color=col, ms=3.5, lw=1.5)
        ax.set_title(f"{name}: right-wrist path 12.9-13.5 s", fontsize=10, loc="left", color=INK)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    fig.savefig(os.path.join(OUT, "fig7_wrist_path.png"))
    plt.close(fig)


    r2 = variants["R2. G + foot-contact root motion (rejected)"]
    hip_fin = (final[:, 23] + final[:, 24]) / 2
    hip_r2 = (r2[:, 23] + r2[:, 24]) / 2
    path = lambda hp: np.linalg.norm(np.diff(hp[:, [0, 2]], axis=0), axis=1).sum()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, (hip_fin[:, 0] - hip_fin[:, 0].mean()) * 100, color="#bbbbbb", lw=5,
            label="Video (2D pelvis, reference)")
    ax.plot(t, (hip_fin[:, 0] - hip_fin[:, 0].mean()) * 100, color=C_REF, lw=1.6,
            label=f"Refined (final): path {path(hip_fin):.1f} m")
    ax.plot(t, (hip_r2[:, 0] - hip_r2[:, 0].mean()) * 100, color=C_ALT, lw=1.6,
            label=f"Foot-contact root motion (rejected): path {path(hip_r2):.1f} m")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pelvis sideways x (cm)")
    ax.set_title("Body position vs. video: foot-contact root motion drifts away (rejected)", loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(os.path.join(OUT, "fig8_body_motion.png"))
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    ax.plot(t, (final[:, 31, 1] - final[:, 29, 1]) * 100, color=C_REF, lw=2.4, label="After flattening")
    ax.plot(t, (f[:, 31, 1] - f[:, 29, 1]) * 100, color=C_PROV, lw=1.1, label="Before (toe drops)")
    on = np.minimum(final[:, 29, 1], final[:, 31, 1]) < 0.03
    ax.fill_between(t, 0, 1, where=on, transform=ax.get_xaxis_transform(),
                    color="#bbbbbb", alpha=0.3, lw=0, label="left foot on floor")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("toe − heel height (cm)")
    ax.set_title("Left foot: toe height relative to heel", loc="left", color=INK)
    ax.set_ylim(-9, 13)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax = axs[1]
    fr = int(np.argmax(on & (np.arange(T) > 30)))
    for seq, col, name in [(f, C_PROV, "Before"), (final, C_REF, "After")]:
        p = seq[fr, [27, 29, 31]].copy()
        fwd = p[2, [0, 2]] - p[1, [0, 2]]
        fwd /= np.linalg.norm(fwd)
        x = (p[:, [0, 2]] - p[1, [0, 2]]) @ fwd * 100
        y = (p[:, 1] - final[fr, 29, 1]) * 100
        ax.plot([x[1], x[0], x[2], x[1]], [y[1], y[0], y[2], y[1]], "-o", color=col, ms=5, label=name)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_aspect("equal")
    ax.set_xlabel("forward (cm)")
    ax.set_ylabel("height (cm)")
    ax.set_title(f"Side view, {fr / FPS:.1f} s (heel–ankle–toe)", loc="left", color=INK, fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(os.path.join(OUT, "fig9_foot_flattening.png"))
    plt.close(fig)

    print(f"\nSaved metrics and figures → {OUT}")


if __name__ == "__main__":
    main()
