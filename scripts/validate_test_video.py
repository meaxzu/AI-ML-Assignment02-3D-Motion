import os, sys
from glob import glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p1_2_post_processing import (
    load_raw_keypoints, load_image_landmarks, create_height_corrected_target,
    refine_motion, temporal_smoothing, normalize_bone_lengths,
    create_height_corrected_target_smooth,
)
from evaluate_postprocessing import jitter, bone_cv, ground_metrics, FPS

TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
OUT = os.path.join(ROOT, "data", "output", "evaluation")
os.makedirs(OUT, exist_ok=True)


def skating_per_foot(s):
    out = {}
    for j, side in ((31, "L"), (32, "R")):
        on = s[1:, j, 1] < 0.03
        sp = np.linalg.norm(np.diff(s[:, j, [0, 2]], axis=0), axis=1) * FPS
        out[side] = sp[on].mean() * 100 if on.any() else np.nan
    return out


def main():
    rows = []
    for path in glob(f"{TEST_DIR}/*.npz"):
        name = os.path.basename(path).replace(".npz", "")
        raw = load_raw_keypoints(path)
        img = load_image_landmarks(path)

        grounded = create_height_corrected_target_smooth(normalize_bone_lengths(temporal_smoothing(raw)))
        airborne = int((np.min(grounded[:, 29:33, 1], axis=1) > 0.03).sum())

        for label, s in (("Provided", create_height_corrected_target(raw)),
                         ("Refined (final)", refine_motion(raw, img))):
            mx, _, pen, depth = ground_metrics(s)
            sk = skating_per_foot(s)
            rows.append({
                "video": name, "method": label, "frames": len(s),
                "jitter (mm/frame^2)": jitter(s), "bone length CV (%)": bone_cv(s),
                "max vertical pop (cm)": mx, "foot below ground >1cm (%)": pen,
                "skating L foot (cm/s)": sk["L"], "skating R foot (cm/s)": sk["R"],
                "min pelvis height (m)": ((s[:, 23, 1] + s[:, 24, 1]) / 2).min(),
                "frames detected as airborne": airborne if label != "Provided" else np.nan,
            })

    table = pd.DataFrame(rows).round(2)
    table.to_csv(os.path.join(OUT, "validation_test_videos.csv"), index=False)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
