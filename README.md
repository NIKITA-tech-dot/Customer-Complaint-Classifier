# Customer Complaint Classification System
The Customer Complaint Classification System is a Machine Learning and Natural Language Processing (NLP) project that automatically classifies electricity customer complaints into different categories.
The system analyzes the complaint text and predicts its appropriate category using TF-IDF (Term Frequency–Inverse Document Frequency) and Logistic Regression.
A simple interactive web application is developed using Streamlit, where users can enter a complaint and instantly view its predicted category.

# Project Objectives
- Automate the classification of electricity customer complaints.
- Apply NLP techniques to understand text-based complaints.
- Build a Machine Learning classification model.
- Develop an interactive web application using Streamlit.

# Dataset Description
The project uses a dataset named "complaints.csv".
  - Dataset Information:
     Total Records: 400
     Total Columns: 3
     Missing Values: 0

  - Dataset Columns:
     Column| Description
     ticket_id| Unique complaint ID
     message| Customer complaint text
     category| Complaint category

  - Complaint Categories:
     Category| Records
     Billing| 110
     No Supply| 100
     Meter Fault| 80
     New Connection| 60
     Other| 50

# Technologies & Libraries Used
- Programming Language: Python
- Data Analysis: Pandas
- Machine Learning: Scikit-learn
- NLP: TF-IDF Vectorization
- ML Algorithm: Logistic Regression
- Data Visualization: Matplotlib
- Web Framework: Streamlit
- Model Storage: Pickle
- Development Environment: VS Code 

# Project Workflow
1. Data Collection: Load the electricity customer complaints dataset using Pandas.
2. Data Preprocessing: Handle missing values, clean complaint text, remove unnecessary characters, and prepare the text for model training.
3. Text Vectorization: Convert textual complaints into numerical features using TF-IDF Vectorization.
4. Model Training: Train a Logistic Regression classification model using the prepared complaint data.
5. Model Testing: Split the dataset into 80% training data and 20% testing data.
6. Model Evaluation: Evaluate the model using accuracy score, classification report, and confusion matrix.
7. Model Saving: Save the trained Machine Learning pipeline as "complaint_model.pkl" using Pickle.
8. Web Application: Develop an interactive Streamlit application to accept customer complaints and display predicted categories.

# Project Structure
Customer-Complaint-Classifier system
│
├── complaints.csv
├── text_cleaning.py
├── train.py
├── complaint_model.pkl
├── app.py
└── README.md

# How to Run the Project
- Step 1: Clone the repository
  git clone https://github.com/NIKITA-tech-dot/Customer-Complaint-Classifier

- Step 2: Navigate to the project folder
   cd Customer-Complaint-Classifier

- Step 3: Install the required libraries
  pip install streamlit, pandas, scikit-learn, matplotlib

- Step 4: Train the Machine Learning model
  python train.py

- Step 5: Run the Streamlit application
  streamlit run app.py

- Step 6: Open the application
  The application will open in your browser. Enter a customer complaint and click Predict to see the classification result.

