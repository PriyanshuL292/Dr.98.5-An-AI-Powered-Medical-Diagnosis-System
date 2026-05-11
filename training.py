import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
dataset = pd.read_csv("data/processed_data.csv")

# Features and labels
features = dataset.drop("Disease", axis=1)
labels = dataset["Disease"]

# Split dataset
X_train_set, X_test_set, y_train_set, y_test_set = train_test_split(
    features,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Improved Random Forest
rf_classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train model
rf_classifier.fit(X_train_set, y_train_set)

# Predictions
y_predictions = rf_classifier.predict(X_test_set)

# Accuracy
accuracy = accuracy_score(y_test_set, y_predictions)

print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# Classification report
print("\n📊 Classification Report:\n")
print(classification_report(y_test_set, y_predictions))

# Confusion matrix
print("\n🧠 Confusion Matrix:\n")
print(confusion_matrix(y_test_set, y_predictions))

# Feature importance
importance_df = pd.DataFrame({
    "Feature": features.columns,
    "Importance": rf_classifier.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n🔥 Top Important Symptoms:\n")
print(importance_df.head(15))