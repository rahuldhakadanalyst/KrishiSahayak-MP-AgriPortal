"""
generate_demo_dataset.py - makes a PLACEHOLDER dataset so the web app has something to
train and serve out of the box.

This is NOT your real mp_master_crop_dataset.csv (that file was never uploaded to me, only
your scripts and reports were). It is a synthetic stand-in, built from the exact schema in
config.py (same columns, same 12 crops, same category spellings, same valid ranges), with
per-crop mean/SD profiles loosely based on general Kharif/Rabi/Zaid agronomy for Madhya
Pradesh. Accuracy on THIS file will not match your documented 91.1% (reports/evaluation_summary.txt
already has that number, from your real run) - it only exists so `train_model.py` and
`evaluate.py` have something to run against, and so the website's "Get Recommendation" tab
returns real, live predictions instead of fake ones.

Replace datasets/mp_master_crop_dataset.csv with your real file and re-run
`python train_model.py && python evaluate.py` to serve your actual model.

    python generate_demo_dataset.py
"""
import numpy as np
import pandas as pd

import config as C

RNG = np.random.default_rng(C.RANDOM_STATE)
ROWS_PER_CROP = 200   # matches the 2,400-row / 12-crop shape noted in VIVA_NOTES.md

# For each crop: dominant season(s) with a weight, and (mean, sd) for every numeric column.
# [ASSUMPTION] loose, generic agronomy figures for demo purposes only - not sourced from
# a real Soil Health Card dataset.
PROFILES = {
    "Cotton":     {"seasons": {"Kharif": 1.0},
                   "N": (280, 25), "P": (20, 4), "K": (320, 30), "pH": (7.3, 0.4),
                   "Temperature": (29, 2.5), "Rainfall": (750, 90)},
    "Maize":      {"seasons": {"Kharif": 1.0},
                   "N": (255, 22), "P": (22, 4), "K": (270, 28), "pH": (6.7, 0.4),
                   "Temperature": (27, 2.2), "Rainfall": (870, 100)},
    "Pigeon_Pea": {"seasons": {"Kharif": 1.0},
                   "N": (170, 20), "P": (17, 3.5), "K": (240, 25), "pH": (6.9, 0.4),
                   "Temperature": (27, 2.3), "Rainfall": (800, 95)},
    "Soybean":    {"seasons": {"Kharif": 1.0},
                   "N": (235, 22), "P": (24, 4), "K": (300, 28), "pH": (6.6, 0.35),
                   "Temperature": (26, 2.0), "Rainfall": (910, 100)},
    "Wheat":      {"seasons": {"Rabi": 1.0},
                   "N": (145, 18), "P": (15, 3), "K": (180, 20), "pH": (7.0, 0.35),
                   "Temperature": (18, 2.0), "Rainfall": (45, 12)},
    "Garlic":     {"seasons": {"Rabi": 1.0},
                   "N": (115, 16), "P": (26, 4), "K": (150, 18), "pH": (6.8, 0.35),
                   "Temperature": (17, 1.8), "Rainfall": (40, 10)},
    "Gram":       {"seasons": {"Rabi": 1.0},
                   "N": (42, 10), "P": (20, 3.5), "K": (120, 15), "pH": (7.2, 0.35),
                   "Temperature": (19, 2.0), "Rainfall": (45, 11)},
    "Mustard":    {"seasons": {"Rabi": 1.0},
                   "N": (105, 15), "P": (18, 3), "K": (105, 15), "pH": (7.3, 0.35),
                   "Temperature": (17, 1.9), "Rainfall": (42, 11)},
    "Onion":      {"seasons": {"Rabi": 0.8, "Kharif": 0.2},
                   "N": (150, 18), "P": (30, 4), "K": (205, 20), "pH": (6.8, 0.35),
                   "Temperature": (20, 2.6), "Rainfall": (55, 25)},
    "Potato":     {"seasons": {"Rabi": 1.0},
                   "N": (205, 18), "P": (35, 4.5), "K": (255, 22), "pH": (6.0, 0.35),
                   "Temperature": (18, 1.9), "Rainfall": (55, 13)},
    "Tomato":     {"seasons": {"Kharif": 0.5, "Rabi": 0.5},
                   "N": (185, 20), "P": (28, 4), "K": (225, 22), "pH": (6.5, 0.35),
                   "Temperature": (24, 3.2), "Rainfall": (420, 320)},
    "Okra":       {"seasons": {"Kharif": 0.45, "Zaid": 0.55},
                   "N": (155, 18), "P": (20, 3.5), "K": (185, 18), "pH": (6.7, 0.35),
                   "Temperature": (29, 3.0), "Rainfall": (420, 350)},
}

DISTRICTS = C.CATEGORY_VALUES["District"]
SOILS = C.CATEGORY_VALUES["Soil_Type"]
IRRIGATION = C.CATEGORY_VALUES["Irrigation"]


def make_rows(crop, profile, n):
    seasons = RNG.choice(list(profile["seasons"].keys()), size=n, p=list(profile["seasons"].values()))
    row = {"Crop": crop, "Season": seasons}
    for col in ["N", "P", "K", "pH", "Temperature", "Rainfall"]:
        mean, sd = profile[col]
        lo, hi = C.VALID_RANGES[col]
        row[col] = np.clip(RNG.normal(mean, sd, n), lo, hi)
    # [GENERATOR] EC/OC/Humidity are not in the paper's 7 inputs; loose plausible fills only.
    row["EC"] = np.clip(RNG.normal(0.55, 0.12, n), *C.VALID_RANGES["EC"])
    row["OC"] = np.clip(RNG.normal(0.6, 0.12, n), *C.VALID_RANGES["OC"])
    row["Humidity"] = np.clip(RNG.normal(62, 12, n), *C.VALID_RANGES["Humidity"])
    row["District"] = RNG.choice(DISTRICTS, size=n)
    row["Soil_Type"] = RNG.choice(SOILS, size=n)
    row["Irrigation"] = RNG.choice(IRRIGATION, size=n, p=[0.6, 0.4])
    return pd.DataFrame(row)


def main():
    frames = [make_rows(crop, profile, ROWS_PER_CROP) for crop, profile in PROFILES.items()]
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=C.RANDOM_STATE).reset_index(drop=True)  # shuffle
    df = df[C.ALL_COLUMNS]
    df = df.round({"N": 1, "P": 1, "K": 1, "pH": 2, "Temperature": 1, "Rainfall": 1,
                    "EC": 2, "OC": 2, "Humidity": 1})
    C.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.DATA_PATH, index=False)
    print(f"Wrote {len(df)} synthetic rows ({df['Crop'].nunique()} crops) -> {C.DATA_PATH}")
    print("This is a PLACEHOLDER dataset for the live demo only - swap in your real")
    print("mp_master_crop_dataset.csv and retrain before using this for your viva numbers.")


if __name__ == "__main__":
    main()
