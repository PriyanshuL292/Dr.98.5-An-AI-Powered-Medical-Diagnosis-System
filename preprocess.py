import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

DATA_FOLDER = "data"


def load_data():
    all_data = []

    for file in os.listdir(DATA_FOLDER):
        file_path = os.path.join(DATA_FOLDER, file)

        if file.endswith(".csv"):
            df = pd.read_csv(file_path, encoding="ISO-8859-1")

        elif file.endswith((".xls", ".xlsx")):
            df = pd.read_excel(file_path)

        else:
            continue

        all_data.append(df)

    if not all_data:
        raise FileNotFoundError("No dataset found in data folder")

    return pd.concat(all_data, ignore_index=True)


def preprocess_data(df):
    df.fillna(0, inplace=True)

    df["Disease"] = df["Disease"].astype(str)

    label_encoder = LabelEncoder()
    df["Disease"] = label_encoder.fit_transform(df["Disease"])

    symptom_columns = [col for col in df.columns if col != "Disease"]

    scaler = MinMaxScaler()
    df[symptom_columns] = scaler.fit_transform(df[symptom_columns])

    return df


os.makedirs("data", exist_ok=True)

raw_df = load_data()
processed_df = preprocess_data(raw_df)

processed_df.to_csv("data/processed_data.csv", index=False)

print("Processed data saved successfully")