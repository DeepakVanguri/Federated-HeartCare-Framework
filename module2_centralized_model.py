import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
data = pd.concat([
    pd.read_csv("typical.csv"),
    pd.read_csv("athletic.csv"),
    pd.read_csv("diver.csv")
])

# ---- CLEAN COLUMN NAMES ----
data.columns = data.columns.str.strip().str.lower()

print("Columns after cleaning:", data.columns.tolist())

# ---- DETECT TARGET COLUMN ----
TARGET_CANDIDATES = ["num", "target", "class", "diagnosis"]

target_col = None
for col in TARGET_CANDIDATES:
    if col in data.columns:
        target_col = col
        break

if target_col is None:
    raise RuntimeError(
        f"No target column found. Columns = {data.columns.tolist()}"
    )

print(f"✔ Using target column: {target_col}")

# ---- DROP NON-FEATURE COLUMNS ----
DROP_COLS = ["id", "dataset", "user_type"]

X = data.drop(columns=DROP_COLS + [target_col], errors="ignore")
y = data[target_col]

# ---- TRAIN / TEST ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"✔ Centralized Model Accuracy: {acc:.4f}")