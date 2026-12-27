"""
config.py - every constant the pipeline uses, in one place.

Each value is tagged with where it comes from:
  [PAPER]      stated in the research paper (the 7-page "Integrated Smart Assistance Portal" paper)
  [GENERATOR]  taken from generate_crop_datasets.py, the script that made the CSVs
  [ASSUMPTION] our own choice, not specified in the paper or synopsis - say so in the viva
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "datasets" / "mp_master_crop_dataset.csv"   # one CSV, or a folder of per-crop CSVs
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# ---- reproducibility and splitting
RANDOM_STATE = 42     # [GENERATOR] same seed the generator uses
TEST_SIZE = 0.15      # [PAPER] 70 / 15 / 15 train / validation / test, stratified by crop
VAL_SIZE = 0.15
CV_FOLDS = 5          # [PAPER] five-fold cross-validation on the training set

# ---- schema, exactly as written by generate_crop_datasets.py
TARGET = "Crop"
ALL_COLUMNS = ["N", "P", "K", "pH", "EC", "OC", "Temperature", "Humidity", "Rainfall",
               "Soil_Type", "District", "Season", "Irrigation", "Crop"]

# ---- which columns the model sees
# "paper": Eq. (1) of the paper, x = (N, P, K, pH, Td, Rd, s)                  [PAPER]
# "full":  every input column the generator writes (EC, OC, Humidity, soil, district, irrigation)  [GENERATOR]
FEATURE_SETS = {
    "paper": {"numeric": ["N", "P", "K", "pH", "Temperature", "Rainfall"],
              "categorical": ["Season"]},
    "full": {"numeric": ["N", "P", "K", "pH", "EC", "OC", "Temperature", "Humidity", "Rainfall"],
             "categorical": ["Soil_Type", "District", "Season", "Irrigation"]},
}
DEFAULT_FEATURE_SET = "paper"

# ---- Random Forest
# [PAPER] B = 200 trees, maximum depth 18, minimum 2 samples per leaf, Gini impurity
RF_PARAMS = {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2, "criterion": "gini"}
# [ASSUMPTION] small grid around the paper's values, used only by train_model.py --tune
TUNE_GRID = {"max_depth": [12, 18, None], "min_samples_leaf": [1, 2, 4]}

# ---- validity rules (used for training rows AND for live predictions)
# pH 3.0-10.0 and "negative nutrient is rejected" come from the paper (Sec. III-D, test TC-09).
# Every other bound is a loose plausibility limit we chose [ASSUMPTION].
VALID_RANGES = {
    "N": (0, 1000), "P": (0, 200), "K": (0, 1500), "pH": (3.0, 10.0),
    "EC": (0, 5), "OC": (0, 3), "Temperature": (5, 50), "Humidity": (0, 100), "Rainfall": (0, 3000),
}
# Allowed categories, spelled exactly as the generator writes them [GENERATOR]
# (the paper only mentions Kharif and Rabi; Zaid appears in the data for Okra - see VIVA_NOTES.md)
CATEGORY_VALUES = {
    "Soil_Type": ["Black Cotton (Regur)", "Alluvial", "Red and Yellow", "Sandy Loam"],
    "District": ["Indore", "Guna", "Bhopal", "Ujjain", "Dewas", "Sehore", "Sagar", "Vidisha",
                 "Hoshangabad", "Jabalpur", "Mandsaur", "Ratlam"],
    "Season": ["Kharif", "Rabi", "Zaid"],
    "Irrigation": ["Irrigated", "Rainfed"],
}

# ---- diagnostics
OVERFIT_WARN_GAP = 0.05   # [ASSUMPTION] flag when train accuracy beats test accuracy by more than 5 points
