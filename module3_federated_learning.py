import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

datasets = {
    "Typical": "typical.csv",
    "Athletic": "athletic.csv",
    "Diver": "diver.csv"
}

# ---- POSSIBLE TARGET COLUMN NAMES ----
TARGET_CANDIDATES = ["num", "target", "class", "diagnosis"]

# ---- NON-FEATURE COLUMNS ----
DROP_COLS = ["id", "dataset", "user_type"]

for user, file in datasets.items():
    data = pd.read_csv(file)

    # ---- CLEAN COLUMN NAMES ----
    data.columns = data.columns.str.strip().str.lower()

    print(f"\nProcessing {file}")
    print("Columns:", data.columns.tolist())

    # ---- DETECT TARGET COLUMN ----
    target_col = None
    for col in TARGET_CANDIDATES:
        if col in data.columns:
            target_col = col
            break

    if target_col is None:
        raise RuntimeError(
            f"No target column found in {file}. Columns = {data.columns.tolist()}"
        )

    print(f"✔ Using target column: {target_col}")

    # ---- PREPARE DATA ----
    X = data.drop(columns=DROP_COLS + [target_col], errors="ignore")
    y = data[target_col]

    # ---- TRAIN MODEL ----
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # ---- SAVE MODEL ----
    filename = f"model_{user.lower()}.pkl"
    joblib.dump(model, filename)

    print(f"✔ Saved {filename}")