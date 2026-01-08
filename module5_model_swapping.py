import joblib

models = {
    "Typical": joblib.load("model_typical.pkl"),
    "Athletic": joblib.load("model_athletic.pkl"),
    "Diver": joblib.load("model_diver.pkl")
}

current_model = models["Typical"]

def swap_model(state):
    global current_model
    current_model = models[state]
    print(f"🔁 Model switched to {state}")

swap_model("Athletic")