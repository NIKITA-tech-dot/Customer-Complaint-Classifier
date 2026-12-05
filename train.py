import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from text_cleaning import clean_text

# STEP 1: Load dataset
df = pd.read_csv("complaints.csv")
print("Dataset Loaded Successfully!")
print(df.head())

# STEP 2: Remove missing values
df = df.dropna(subset=["message", "category"]).copy()


# STEP 3: Clean complaint text
df["cleaned_text"] = df["message"].apply(
    lambda x: clean_text(str(x))
)

df["category"] = df["category"].astype(str).str.strip()

# Remove empty messages
df = df[df["cleaned_text"].str.strip() != ""]

print("\nCleaned Dataset:")
print(df[["message", "cleaned_text", "category"]].head())


# STEP 4: Separate input and output
X = df["cleaned_text"]
y = df["category"]


# STEP 5: Split dataset (80% training, 20% testing)

stratify_data = y if (
    y.value_counts().min() >= 2
    and int(0.2 * len(y)) >= y.nunique()
) else None

if stratify_data is None:
    print("\nWarning: Using normal train/test split.")

X_train, X_test, y_train, y_test, original_train, original_test = (
    train_test_split(
        X,
        y,
        df["message"],
        test_size=0.2,
        random_state=42,
        stratify=stratify_data
    )
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# STEP 6: Create TF-IDF + Logistic Regression pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# STEP 7: Train model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


# STEP 8: Predict test data
predictions = model.predict(X_test)


# STEP 9: Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


# STEP 10: Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# STEP 11: Confusion Matrix

cm = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

# Create centred confusion matrix
fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    cmap="Blues",
    xticks_rotation=45,
    ax=ax,
    colorbar=False
)

ax.set_title(
    "Complaint Classification Confusion Matrix",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Predicted Category", fontsize=12)
ax.set_ylabel("Actual Category", fontsize=12)

# Centre and adjust graph
fig.tight_layout()

# Save confusion matrix image
fig.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("\nConfusion Matrix Saved Successfully!")


# STEP 12: Find three wrong predictions

results = pd.DataFrame({
    "Complaint": original_test.values,
    "Cleaned Text": X_test.values,
    "Actual Category": y_test.values,
    "Predicted Category": predictions
})

wrong_predictions = results[
    results["Actual Category"] !=
    results["Predicted Category"]
]

print("\nTotal Wrong Predictions:", len(wrong_predictions))

print("\nTHREE WRONG PREDICTIONS:")

if len(wrong_predictions) > 0:

    for i, (_, row) in enumerate(
        wrong_predictions.head(3).iterrows(), start=1
    ):

        print(f"\nWrong Prediction {i}")

        print("Original Complaint:", row["Complaint"])
        print("Cleaned Text:", row["Cleaned Text"])
        print("Actual Category:", row["Actual Category"])
        print("Predicted Category:", row["Predicted Category"])

        print(
            "Possible Reason: The complaint may contain "
            "similar words used in different categories. "
            "The model may need more examples to distinguish them."
        )

else:
    print("No wrong predictions found in the test data.")


# Save three wrong predictions
wrong_predictions.head(3).to_csv(
    "wrong_predictions.csv",
    index=False
)


# STEP 13: Save trained model

with open("complaint_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully!")

print("\nPROJECT TRAINING AND EVALUATION COMPLETED!")