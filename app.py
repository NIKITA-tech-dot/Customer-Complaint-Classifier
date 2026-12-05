import streamlit as st
import pickle
from text_cleaning import clean_text

# Load trained model
with open("complaint_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page settings
st.set_page_config(
    page_title="Customer Complaint Classifier",
    page_icon="📩",
    layout="centered"
)

# Page title
st.title("📩 Customer Complaint Classification System")

st.write(
    "Enter your electricity complaint below "
    "and the system will predict its category."
)

# Complaint input
complaint = st.text_area(
    "Enter Your Complaint:",
    placeholder="Example: my electricity bill is to high"
)

# Predict button
if st.button("Predict Complaint"):

    if complaint.strip() == "":
        st.warning("Please enter a complaint first.")

    else:
        # Clean complaint text
        cleaned_complaint = clean_text(complaint)

        # Predict category
        prediction = model.predict([cleaned_complaint])[0]

        # Display results
        st.success("Prediction Completed Successfully!")

        st.subheader("Prediction Result")

        st.write("**Original Complaint:**")
        st.write(complaint)

        st.write("**Cleaned Complaint:**")
        st.write(cleaned_complaint)

        st.write("**Predicted Category:**")

        st.info(prediction.replace("_", " ").title())

