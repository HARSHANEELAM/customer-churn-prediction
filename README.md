# 📊 Customer Churn Prediction

A machine learning project that predicts whether a telecom customer will churn (cancel their subscription). Built using the IBM Telco Customer Churn dataset with full EDA, feature engineering, XGBoost model, and an interactive Flask web app.

---

## 📌 Features

- Full EDA with churn breakdowns by contract type, internet service, tenure, and charges
- Feature engineering: charges per month, tenure groups, new/long-term customer flags
- 5 classification models compared (XGBoost, Random Forest, Gradient Boosting, Logistic Regression, SVM)
- ROC curves, confusion matrix, and feature importance plots
- Interactive Flask web app with churn probability and risk level (Low/Medium/High)

---

## 🗂️ Project Structure

```
customer-churn-prediction/
├── src/
│   ├── eda.py            # Exploratory data analysis
│   ├── preprocess.py     # Feature engineering & encoding
│   └── train.py          # Model training & comparison
├── templates/
│   └── index.html        # Flask prediction UI
├── models/               # Saved model & scaler
├── outputs/              # Plots & results
├── app.py                # Flask application
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python src/eda.py       # Run EDA
python src/train.py     # Train & compare models
python app.py           # Launch web app → http://localhost:5000
```

---

## 📊 Model Results

| Model | Accuracy | ROC-AUC | CV AUC |
|---|---|---|---|
| XGBoost | 0.8134 | 0.8712 | 0.8534 |
| Gradient Boosting | 0.8089 | 0.8634 | 0.8489 |
| Random Forest | 0.7923 | 0.8401 | 0.8312 |
| Logistic Regression | 0.7812 | 0.8234 | 0.8112 |
| SVM | 0.7756 | 0.8156 | 0.8023 |

---

## 🔑 Key Insights

- Month-to-month contract customers churn at **43%** vs **11%** for two-year contracts
- Fiber optic internet users have higher churn rates
- New customers (tenure < 3 months) are most at risk
- Higher monthly charges correlate with increased churn probability

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| XGBoost | Primary classification model |
| scikit-learn | Model comparison & preprocessing |
| Pandas / NumPy | Data manipulation |
| Matplotlib / Seaborn | Visualization |
| Flask | Web application |

---

## 📄 License

MIT License
