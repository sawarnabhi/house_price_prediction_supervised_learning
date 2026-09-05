# California House Price Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20App-green?style=flat&logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas)

An end-to-end Machine Learning application designed to predict median housing prices in California based on key census and property metrics. Features an interactive Flask web UI and visualization tools for model performance analysis.

---

## 📌 Project Features

* **Data Processing & Engineering:** Cleaned, structured, and preprocessed raw California census data.
* **Model Training & Selection:** Evaluated multiple regression models (`model_selection.py`) to select the best performer.
* **Interactive Web Interface:** User-friendly HTML interface allowing real-time parameter inputs for instantly predicted house values.
* **Accuracy Evaluation:** Built-in plotting script (`prediction_accurasy.py`) to visually compare actual median values against model predictions using `matplotlib`.

---

## 📁 Project Structure

```text
California_House_Prediction/
├── documents/                  # Dataset directory
│   ├── housing.csv             # Raw California census dataset
│   ├── input.csv               # Sample input parameters for prediction
│   └── output.csv              # Model generated prediction outputs
├── templates/                  # Frontend HTML templates
│   └── index.html              # Interactive web interface
├── .gitignore                  # Git tracking rules
├── main.py                     # Flask application server
├── model_selection.py          # Model evaluation and metric comparison
├── prediction_accurasy.py      # Plotting script for actual vs predicted prices
└── project.py                  # Core ML pipeline logic and data processing
