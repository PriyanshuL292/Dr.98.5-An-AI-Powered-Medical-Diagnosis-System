import pandas as pd
import numpy as np
from joblib import load

# Load model and scaler
model = load("models/disease_prediction_model.joblib")
scaler = load("models/scaler.joblib")

# Load label mapping
label_mapping = pd.read_csv("models/label_mapping.csv")
inverse_label_mapping = dict(
    zip(label_mapping["Encoded"], label_mapping["Disease"])
)

# Load features
df = pd.read_csv("data/processed_data.csv")
trained_features = [col for col in df.columns if col != "Disease"]

def predict_disease(input_symptoms):

    if not isinstance(input_symptoms, list):
        print("Input should be a list")
        return

    # Empty test vector
    test_input = pd.DataFrame(
        np.zeros((1, len(trained_features))),
        columns=trained_features
    )

    # Mark symptoms
    for symptom in input_symptoms:
        if symptom in trained_features:
            test_input[symptom] = 1

    # Scale input
    test_input_scaled = scaler.transform(test_input)

    # Prediction probabilities
    probabilities = model.predict_proba(test_input_scaled)[0]

    # Top 3 diseases
    top_3_indices = np.argsort(probabilities)[-3:][::-1]

    print("\n🩺 Top Predicted Diseases:\n")

    for index in top_3_indices:
        disease = inverse_label_mapping.get(index, "Unknown")
        confidence = probabilities[index] * 100

        print(f"{disease} --> {confidence:.2f}%")

# Example
example_symptoms = [
    "Runny Nose",
    "Sneezing",
    "Cough",
    "Sore Throat",
    "Mild Fever"
]

predict_disease(example_symptoms)