# Customer-Complaint-Classifier
Customer Complaint Classifier is a Machine Learning-based web application that automatically classifies electricity complaints into different categories using Natural Language Processing (NLP).

# Features
- Accepts customer complaints as text input.
- Cleans and preprocesses complaint text.
- Predicts the complaint category using a trained ML model.
- Displays the cleaned text and prediction result.
- Simple and user-friendly Streamlit interface.

# Technologies Used
- Python
- Machine Learning
- NLP
- Pandas
- Scikit-learn
- Streamlit

# Project Structure
- "complaints.csv" – Complaint dataset
- "text_cleaning.py" – Text preprocessing
- "train.py"-Train ml model
- "complaint_model.pkl" – Trained ML model
- "app.py" – Streamlit web application
  
# How to Run
1. Clone the repository.
2. Install the required libraries:
   pip install streamlit pandas scikit-learn
3. Run the application:
   streamlit run app.py
   
# Output
The application displays the cleaned complaint text and its predicted category.
