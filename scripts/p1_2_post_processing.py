import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
from scipy.signal import savgol_filter
from scipy.ndimage import maximum_filter1d, median_filter, binary_dilation
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)

SMOOTH_WINDOW = 9
SMOOTH_POLY = 3
GROUND_WINDOW = 9
GROUND_POLY = 2
GROUND_MAX_RISE = 0.02
VIS_THRESHOLD = 0.5
FOOT_JOINTS = [29, 30, 31, 32]
CONTACT_HEIGHT = 0.05
ROOT_DETREND = 91
AIR_HEIGHT = 0.03
AIR_MARGIN = 6
FLAT_CONTACT = 0.06
FLAT_FULL = 0.02
FLAT_SMOOTH = 9
SCALE_SEGMENTS = [(11, 23), (12, 24), (23, 25), (24, 26), (25, 27), (26, 28)]

LIMB_CHAINS = {
    "L_arm": [11, 13, 15], "R_arm": [12, 14, 16],
    "L_leg": [23, 25, 27], "R_leg": [24, 26, 28],
}
END_CHILDREN = {15: [17, 19, 21], 16: [18, 20, 22], 27: [29, 31], 28: [30, 32]}


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def load_visibility(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])
    vis = df.sort_values(["frame", "landmark"])["visibility"].values.astype(float)
    return vis.reshape(-1, 33)


def load_image_landmarks(npz_path):
    f = np.load(npz_path, allow_pickle=True)
    if "image" not in f.files:
        return None
    img = f["image"].astype(float).reshape(-1, 33, 6)
    w, h = f["image_size"]
    return np.stack([img[:, :, 2] * w, img[:, :, 3] * h], axis=-1)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def interpolate_low_visibility(seq, vis, threshold=VIS_THRESHOLD, joints=None):
    out = seq.copy()
    t = np.arange(len(seq))
    if joints is None:
        joints = range(seq.shape[1])
    for j in joints:
        ok = vis[:, j] >= threshold
        if ok.all() or ok.sum() < 2:
            continue
        for k in range(3):
            out[~ok, j, k] = np.interp(t[~ok], t[ok], seq[ok, j, k])
    return out


def temporal_smoothing(seq, window=SMOOTH_WINDOW, poly=SMOOTH_POLY):
    return savgol_filter(seq, window_length=window, polyorder=poly, axis=0)


def create_height_corrected_target_smooth(seq, window=GROUND_WINDOW, poly=GROUND_POLY,
                                          max_rise=GROUND_MAX_RISE):
    out = seq.copy()
    foot_y = np.minimum(out[:, 31, 1], out[:, 32, 1])
    ground = foot_y.copy()
    if max_rise is not None:
        for t in range(1, len(foot_y)):
            ground[t] = ground[t - 1] + min(foot_y[t] - ground[t - 1], max_rise)
    ground = savgol_filter(ground, window_length=window, polyorder=poly)
    out[:, :, 1] -= ground[:, None]
    return out


def normalize_bone_lengths(seq):
    out = seq.copy()
    target = {}
    for part in ("arm", "leg"):
        Lc, Rc = LIMB_CHAINS["L_" + part], LIMB_CHAINS["R_" + part]
        for i in range(2):
            ml = np.median(np.linalg.norm(seq[:, Lc[i + 1]] - seq[:, Lc[i]], axis=1))
            mr = np.median(np.linalg.norm(seq[:, Rc[i + 1]] - seq[:, Rc[i]], axis=1))
            target[(Lc[i], Lc[i + 1])] = target[(Rc[i], Rc[i + 1])] = (ml + mr) / 2

    for chain in LIMB_CHAINS.values():
        for i in range(2):
            a, b = chain[i], chain[i + 1]
            d = seq[:, b] - seq[:, a]
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            new_b = out[:, a] + d * target[(a, b)]
            shift = new_b - out[:, b]
            out[:, b] = new_b
            below = [chain[2]] if i == 0 else []
            for j in below + END_CHILDREN.get(chain[2], []):
                out[:, j] += shift
    return out


def restore_jump_height(seq, image2d, air_h=AIR_HEIGHT, margin=AIR_MARGIN):
    ratios = [np.linalg.norm(seq[:, a] - seq[:, b], axis=1) /
              np.maximum(np.linalg.norm(image2d[:, a] - image2d[:, b], axis=1), 1.0)
              for a, b in SCALE_SEGMENTS]
    m_per_px = savgol_filter(median_filter(np.min(ratios, axis=0), 15), 31, 1)
    pel_2d = savgol_filter((image2d[:, 23] + image2d[:, 24]) / 2, 9, 3, axis=0)
    h2d = -(pel_2d[:, 1] - pel_2d[0, 1]) * m_per_px

    foot = np.min(seq[:, FOOT_JOINTS, 1], axis=1)
    air = binary_dilation(foot > air_h, iterations=margin)
    idx = np.where(air)[0]
    if len(idx) == 0:
        return seq.copy()

    hip = (seq[:, 23, 1] + seq[:, 24, 1]) / 2
    new_hip = hip.copy()
    for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        a, b = run[0], run[-1]
        new_hip[run] = (np.interp(run, [a, b], [hip[a], hip[b]]) +
                        h2d[run] - np.interp(run, [a, b], [h2d[a], h2d[b]]))
    out = seq.copy()
    out[:, :, 1] += (new_hip - hip)[:, None]
    return out


def restore_lateral_position(seq, image2d):
    ratios = [np.median(np.linalg.norm(seq[:, a] - seq[:, b], axis=1) /
                        np.maximum(np.linalg.norm(image2d[:, a] - image2d[:, b], axis=1), 1.0))
              for a, b in SCALE_SEGMENTS[2:]]
    m_per_px = float(np.median(ratios))
    pel_x = savgol_filter((image2d[:, 23, 0] + image2d[:, 24, 0]) / 2, 9, 2)
    out = seq.copy()
    out[:, :, 0] += ((pel_x - pel_x.mean()) * m_per_px)[:, None]
    return out


def estimate_root_motion(seq, contact_h=CONTACT_HEIGHT, detrend=ROOT_DETREND):
    out = seq.copy()
    T = len(seq)
    feet = [(seq[:, 29] + seq[:, 31]) / 2, (seq[:, 30] + seq[:, 32]) / 2]
    root = np.zeros((T, 2))
    for t in range(1, T):
        moves = [f[t, [0, 2]] - f[t - 1, [0, 2]] for f in feet
                 if f[t, 1] < contact_h and f[t - 1, 1] < contact_h]
        root[t] = root[t - 1] - (np.mean(moves, axis=0) if moves else 0.0)
    if detrend:
        root -= savgol_filter(root, window_length=detrend, polyorder=1, axis=0)
    out[:, :, 0] += root[:, 0, None]
    out[:, :, 2] += root[:, 1, None]
    return out


def flatten_grounded_feet(seq, contact_h=FLAT_CONTACT, full_h=FLAT_FULL, smooth=FLAT_SMOOTH):
    out = seq.copy()
    for heel, toe in ((29, 31), (30, 32)):
        low = np.minimum(seq[:, heel, 1], seq[:, toe, 1])
        w = np.clip((contact_h - low) / (contact_h - full_h), 0.0, 1.0)
        w = np.clip(savgol_filter(w, smooth, 2), 0.0, 1.0)
        out[:, toe, 1] += w * np.maximum(seq[:, heel, 1] - seq[:, toe, 1], 0.0)
    return out


def fix_ground_penetration(seq):
    out = seq.copy()
    depth = np.maximum(0.0, -np.min(out[:, FOOT_JOINTS, 1], axis=1))
    lift = savgol_filter(maximum_filter1d(depth, 5), window_length=7, polyorder=2)
    lift = np.maximum(lift, depth)
    out[:, :, 1] += lift[:, None]
    return out


def refine_motion(raw_seq, image2d=None):
    seq = temporal_smoothing(raw_seq)
    seq = normalize_bone_lengths(seq)
    seq = create_height_corrected_target_smooth(seq)
    seq = flatten_grounded_feet(seq)
    seq = create_height_corrected_target_smooth(seq)
    if image2d is not None:
        seq = restore_jump_height(seq, image2d)
        seq = restore_lateral_position(seq, image2d)
    seq = fix_ground_penetration(seq)
    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        vis = load_visibility(path)
        np.save(os.path.join(OUT_DIR, f"{base}_vis.npy"), vis)
        image2d = load_image_landmarks(path)
        if image2d is not None:
            np.save(os.path.join(OUT_DIR, f"{base}_image2d.npy"), image2d)

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        refined_seq = refine_motion(raw_seq, image2d)
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), refined_seq)
        export_unity_csv(refined_seq, os.path.join(OUT_DIR, f"{base}_refined.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=30)
    raw = np.load(f"./data/processed/{base}_refined.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
