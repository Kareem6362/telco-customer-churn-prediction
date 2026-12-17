# Telco Customer Churn Prediction & Streamlit Deployment

**Student:** Kareem Khaled  
**Track:** Route Academy — AI/ML Classification Mini-Project  
**Live Deployed App (Streamlit Community Cloud):** https://dj5knpdre5ghuanex76feo.streamlit.app/  
**Dataset:** IBM Telco Customer Churn (`data/Telco-Customer-Churn.csv` — 7,043 records, 21 columns)

## Project Overview
End-to-end machine learning pipeline that predicts whether a telecom customer is at risk of canceling their subscription (`Churn = Yes`) or staying (`Churn = No`), allowing businesses to launch proactive retention offers.

## Observed Results (All 7 Models Compared)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost (Baseline)** | 0.7608 | 0.5329 | 0.8021 | **0.6403** | 0.8432 |
| **Decision Tree** | 0.7410 | 0.5077 | 0.7914 | 0.6186 | 0.8290 |
| **SVM** | 0.7438 | 0.5115 | 0.7727 | 0.6155 | 0.8211 |
| **Logistic Regression** | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8413 |
| **Random Forest** | 0.7651 | 0.5451 | 0.6952 | 0.6110 | 0.8380 |
| **AdaBoost** | 0.7977 | 0.6422 | 0.5374 | 0.5852 | 0.8404 |
| **KNN** | 0.7722 | 0.5734 | 0.5535 | 0.5633 | 0.7965 |

- **Final Tuned Model (`GridSearchCV` 5-fold StratifiedKFold on XGBoost):**  
  `ROC-AUC = 0.8463` | `Accuracy = 0.7764` | `Recall = 0.7246` | `F1-Score = 0.6324` | `Precision = 0.5611`

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Or simply double-click `run_churn_app.bat`.
