# 🌸 Iris Flower Classification

End-to-end machine learning project that predicts the species of an iris flower — **setosa**, **versicolor**, or **virginica** — from its sepal and petal measurements, using a Logistic Regression model trained with scikit-learn.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-orange)
![Pandas](https://img.shields.io/badge/Pandas-EDA-green)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.67%25-brightgreen)

## 📌 Project Overview

This project covers the full ML workflow on the classic Iris dataset:

1. **Data loading & inspection** — shape, data types, summary statistics
2. **Data cleaning** — checked for missing values and removed duplicate rows
3. **Exploratory Data Analysis (EDA)** — species counts, per-species feature means, correlation analysis, and visualizations (count plot, scatter plot, histogram, box plot, correlation heatmap)
4. **Train/test split** — 80/20 stratified split (`random_state=42`)
5. **Model training** — Logistic Regression
6. **Evaluation** — accuracy score, confusion matrix, and classification report
7. **Model saving & reuse** — trained model saved with `joblib` and tested on a new flower

## 📊 Dataset

- **Source:** `iris.csv` (included in this repository)
- **Samples:** 149 flowers after removing 1 duplicate row
- **Features (4):** sepal length (cm), sepal width (cm), petal length (cm), petal width (cm)
- **Target:** `species` — setosa (50), versicolor (50), virginica (49)

## 🏆 Results

| Metric | Score |
|---|---|
| Test accuracy | **96.67%** (29/30 correct) |
| Macro F1-score | 0.97 |
| Setosa precision / recall | 1.00 / 1.00 |
| Versicolor precision / recall | 1.00 / 0.90 |
| Virginica precision / recall | 0.91 / 1.00 |

## 📁 Repository Structure

```
iris-flower-classification/
├── iris_flower_classification.ipynb   # Full notebook: EDA, training, evaluation
├── iris.csv                           # Dataset
├── iris_model.pkl                     # Trained Logistic Regression model (joblib)
└── README.md
```

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn joblib
```

Then open `iris_flower_classification.ipynb` in Jupyter Notebook / Google Colab and run all cells.

## 🔮 Predict with the Saved Model

```python
import joblib
import pandas as pd

model = joblib.load("iris_model.pkl")

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=["sepal length (cm)", "sepal width (cm)",
             "petal length (cm)", "petal width (cm)"]
)

print("Predicted Species:", model.predict(new_flower)[0])
# Predicted Species: setosa
```

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Plotly · scikit-learn · Joblib

## 👤 Author

**Mohammed Sajib** — AI/ML Engineer from Bangladesh

- GitHub: [@mohammedsajib](https://github.com/mohammedsajib)
- LinkedIn: [in/mohammedsajib](https://www.linkedin.com/in/mohammedsajib)
- Kaggle: [kaggle.com/mohammedsajib](https://kaggle.com/mohammedsajib)
- Portfolio: [mohammedsajib.vercel.app](https://mohammedsajib.vercel.app/)
