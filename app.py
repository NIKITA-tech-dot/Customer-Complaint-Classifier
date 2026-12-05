import streamlit as st
import pickle
from text_cleaning import clean_text

# Page configuration
st.set_page_config(
    page_title=" Customer Complaint Classifier",
    page_icon="📋",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    with open("complaint_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()
# Application heading
st.title("📋 Customer Complaint Classifier ")

st.write(
    "Enter your electricity complaint below. "
    "Our Machine Learning model will predict its category."
)

# Complaint input
complaint = st.text_area(
    "Enter Your Complaint",
    placeholder="Example: My electricity bill is too high"
)

# Predict button
if st.button("Predict Complaint"):

    if complaint.strip():

        # Clean complaint
        cleaned_complaint = clean_text(complaint)

        # Predict category
        prediction = model.predict([cleaned_complaint])

        # Display result
        st.success("Complaint Classified Successfully!")

        st.subheader("Prediction Result")
        st.write("**Complaint:**", complaint)
        st.write("**Cleaned Text:**", cleaned_complaint)
        st.write("**Predicted Category:**", prediction[0])

    else:
        st.warning("Please enter a complaint first.")