Vendor Invoice Intelligence System
Freight Cost Prediction & Invoice Risk Flagging

Streamlit App

🚀 Live Demo: Explore the deployed application live here:
🔗 https://vendor-invoice-intelligence-system-rrbbsikfmqmva5dmtpsuax.streamlit.app/

📌 Table of Contents
Project Overview
Live Demo
Business Objectives
Data Sources
Exploratory Data Analysis
Models Used
Evaluation Metrics
Application
Project Structure
How to Run This Project
Author & Contact
📌 Project Overview
This project implements an end-to-end machine learning system designed to support finance teams by:

Predicting expected freight cost for vendor invoices.
Flagging high-risk invoices that require manual review due to abnormal cost, freight, or operational patterns.
🌐 Live Demo
The interactive application is live and accessible in the cloud:
👉 Launch Vendor Invoice Intelligence Portal

🎯 Business Objectives
1. Freight Cost Prediction (Regression)
Objective:
Predict the expected freight cost for a vendor invoice using quantity, invoice value, and historical behavior.

Why it matters:

Freight is a non-trivial component of landed cost.
Poor freight estimation impacts margin analysis and budgeting.
Early prediction improves procurement planning and vendor negotiation.

2. Invoice Risk Flagging (Classification)
Objective:
Predict whether a vendor invoice should be flagged for manual approval due to abnormal cost, freight, or delivery patterns.

Why it matters:

Manual invoice review does not scale.
Financial leakage often occurs in large or complex invoices.
Early risk detection improves audit efficiency and operational control.

📂 Data Sources
⚠️ Note: The dataset (inventory.db) is too large to host on GitHub. You can download it from Google Drive:

📁 Download Dataset from Google Drive

After downloading, place the file at data/inventory.db before running the project.

Data is stored in a relational SQLite database (inventory.db) with the following tables:

vendor_invoice – Invoice-level financial and timing data
purchases – Item-level purchase details
purchase_prices – Reference purchase prices
begin_inventory, end_inventory – Inventory snapshots
SQL aggregation is used to generate invoice-level features.

📊 Exploratory Data Analysis (EDA)
EDA focuses on business-driven questions, such as:

Do flagged invoices have higher financial exposure?
Does freight scale linearly with quantity?
Does freight cost depend on quantity?
Statistical tests (t-tests) are used to confirm that flagged invoices differ meaningfully from normal invoices.

🤖 Models Used
Regression (Freight Prediction)
Linear Regression (baseline)
Decision Tree Regressor
Random Forest Regressor (final model)
Classification (Invoice Flagging)
Logistic Regression (baseline)
Decision Tree Classifier
Random Forest Classifier (final model with GridSearchCV)
Hyperparameter tuning is performed using GridSearchCV with F1-score to handle class imbalance.

📈 Evaluation Metrics
Freight Prediction
MAE
RMSE
R² Score
Invoice Flagging
Accuracy
Precision, Recall, F1-score
Classification report
Feature importance analysis
🖥 End-to-End Application
A Streamlit application demonstrates the complete pipeline:

Input invoice details
Predict expected freight
Flag invoices in real time
Provide human-readable explanations
🔗 Live Application: https://vendor-invoice-intelligence-system-rrbbsikfmqmva5dmtpsuax.streamlit.app/
Open in Streamlit

📁 Project Structure
inventory-invoice-analytics/
│
├── data/
│   └── inventory.db          # ⬅ Download from Google Drive (see Data Sources)
│
├── freight_cost_prediction/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── invoice_flagging/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── inference/
│   ├── predict_freight.py
│   └── predict_invoice_flag.py
│
├── models/
│   ├── predict_freight_model.pkl
│   ├── scaler.pkl
│   └── predict_flag_invoice.pkl
│
├── notebooks/
│   ├── Invoice Flagging.pkl
│   └── Predict Freight Cost.ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
How to Run This Project
Clone the repository:
git clone https://github.com/yogant18/Vendor-Invoice-Intelligence-System.git
cd Vendor-Invoice-Intelligence-System
Install dependencies:
pip install -r requirements.txt
Download dataset:
Download the dataset from Google Drive and place it at data/inventory.db.

Train and Save Best Fit Models (Optional if pre-trained models exist):

python freight_cost_prediction/train.py
python invoice_flagging/train.py
Test Models:
python inference/predict_freight.py
python inference/predict_invoice_flag.py
Launch Application:
streamlit run app.py