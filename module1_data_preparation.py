import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("heart.csv")

# ---- STEP 1: SHOW ORIGINAL COLUMN NAMES ----
print("Original columns:")
print(list(data.columns))

# ---- STEP 2: CLEAN COLUMN NAMES ----
data.columns = data.columns.str.strip().str.lower()

print("\nCleaned columns:")
print(list(data.columns))

# ---- STEP 3: AUTO-DETECT HEART RATE COLUMN ----
HEART_RATE_CANDIDATES = [
    "thalach",
    "thalch",
    "thalachh",
    "max_heart_rate",
    "maxheartrate"
]

heart_rate_col = None
for col in HEART_RATE_CANDIDATES:
    if col in data.columns:
        heart_rate_col = col
        break

if heart_rate_col is None:
    raise RuntimeError(
        f"No heart rate column found. Available columns: {data.columns.tolist()}"
    )

print(f"\n✔ Detected heart-rate column: {heart_rate_col}")

# ---- STEP 4: SIMULATE USER TYPES ----
def simulate_users(df):
    typical = df.copy()
    athletic = df.copy()
    diver = df.copy()

    typical["user_type"] = "Typical"

    athletic.loc[:, heart_rate_col] -= np.random.randint(5, 15, size=len(df))
    athletic["user_type"] = "Athletic"

    diver.loc[:, heart_rate_col] -= np.random.randint(10, 20, size=len(df))
    diver["user_type"] = "Diver"

    return typical, athletic, diver

typical, athletic, diver = simulate_users(data)

# ---- STEP 5: SAVE FILES ----
typical.to_csv("typical.csv", index=False)
athletic.to_csv("athletic.csv", index=False)
diver.to_csv("diver.csv", index=False)

print("\n✔ Module 1 SUCCESSFULLY COMPLETED")