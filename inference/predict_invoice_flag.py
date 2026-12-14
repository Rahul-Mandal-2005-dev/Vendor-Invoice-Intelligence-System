import pandas as pd
import joblib

MODEL_PATH = "models/predict_flag_invoice.pkl"
SCALER_PATH = "models/scaler.pkl"


def load_model(model_path=MODEL_PATH,scalar_path=SCALER_PATH):
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    with open(scalar_path, "rb") as s:
        scalar = joblib.load(s)
    return model,scalar


def predict_invoice_cost(input_data):
    model,scalar = load_model()

    input_df = pd.DataFrame(input_data)
    scalar_df = scalar.transform(input_df)
    input_df['Predicted_Flag'] = model.predict(scalar_df)
    return input_df


if __name__ == "__main__":
    data = {
        "invoice_quantity": [6, 15, 5, 10100, 1935, 23, 4684, 6, 5, 1321],
        "invoice_dollars": [214.26, 140.55, 106.60, 137483.78, 15527.25,234.83, 65403.57, 132.30, 146.80, 12039.71],
        "Freight": [3.47, 8.57, 4.61, 2935.20, 429.20,2.30, 1808.77, 5.29, 15.53, 398.71],
        "total_item_quantity": [6, 15, 5, 10100, 1935,23, 4684, 6, 5, 1321],
        "total_item_dollars": [214.26, 140.55, 106.60, 137483.78, 15527.25,234.83, 65403.57, 132.30, 146.80, 12039.71],
    }

    # "flag_invoice": [0, 0, 0, 1, 1, 0, 1, 0, 0, 1]
    pre = predict_invoice_cost(data)
    print(pre)
