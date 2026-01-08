import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

TARGET_COL = "num"
DROP_COLS = ["id", "dataset", "user_type"]

datasets = {
    "Typical": "typical.csv",
    "Athletic": "athletic.csv",
    "Diver": "diver.csv"
}

for user, file in datasets.items():
    data = pd.read_csv(file)

    X = data.drop(columns=DROP_COLS + [TARGET_COL], errors="ignore")
    y = data[TARGET_COL]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    joblib.dump(model, f"model_{user.lower()}.pkl")
    print(f"✔ Saved model_{user.lower()}.pkl")