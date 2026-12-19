# 🏡 California House Price Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

An end-to-end supervised machine learning web application that predicts median house values across California districts using Scikit-learn and Flask.

---

## 📋 Overview

`house_prediction_supervised_learning` is a complete machine learning pipeline built to estimate residential property prices in California. The project covers data preprocessing, comparative evaluation of four regression algorithms, model serialization with `joblib`, and deployment through an interactive **Flask** web interface where users can input housing features and receive real-time price predictions.

---

## 🎯 Problem Statement

Accurately estimating real estate prices is challenging due to the complex, non-linear relationships between geographical location, property characteristics, and neighborhood demographics. Manual valuation is time-consuming and prone to inconsistency. This project solves that problem by building an automated, data-driven supervised regression model that learns from historical housing data to produce fast and reliable price estimates.

---

## 📁 Folder Structure

```text
house_prediction_supervised_learning/
├── Sample Files/
│   ├── housing.csv               # Kaggle California Housing dataset
│   ├── input.csv                 # Sample unseen/test records for batch inference
│   └── output.csv                # Generated prediction results
├── Scripts/
│   ├── main.py                   # Core training & inference pipeline
│   ├── model_evaluation.py       # Compares 4 regression models via cross-validation
│   └── web.py                    # Flask web server for live predictions
├── templates/
│   └── index.html                # HTML form for the web interface
├── .gitignore                    # Ignores local plot script & temporary artifacts
├── prediction.png                # Actual vs. predicted price visualization
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation
```
---

## 📊 Dataset

- **Source:** Kaggle California Housing Dataset (`Sample Files/housing.csv`)
- **Supporting Files:**
  - `input.csv`: Sample unseen/test records used for batch inference
  - `output.csv`: Generated file storing the predicted house values alongside input features
- **Features Used (9 Inputs):**
  - `longitude` & `latitude` — Geographical coordinates of the district
  - `housing_median_age` — Median age of houses within a block
  - `total_rooms` & `total_bedrooms` — Total number of rooms and bedrooms in a block
  - `population` & `households` — Total residents and households in a block
  - `median_income` — Median household income within a block
  - `ocean_proximity` — Categorical proximity to the ocean (e.g., `INLAND`, `NEAR BAY`, `<1H OCEAN`)

---

## 🛠️ Tools and Technologies

- **Programming Language:** ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat-square&logo=python&logoColor=white)
- **Data Manipulation:** ![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
- **Machine Learning:** ![scikit-learn](https://img.shields.io/badge/-scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) (`Pipeline`, `ColumnTransformer`, `StratifiedShuffleSplit`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`), ![Joblib](https://img.shields.io/badge/-Joblib-4B8BBE?style=flat-square&logo=python&logoColor=white)
- **Web Framework:** ![Flask](https://img.shields.io/badge/-Flask-000000?style=flat-square&logo=flask&logoColor=white) ![HTML5](https://img.shields.io/badge/-HTML5-E34F26?style=flat-square&logo=html5&logoColor=white)
- **Data Visualization:** ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C?style=flat-square&logo=python&logoColor=white)
- **Version Control:** ![Git](https://img.shields.io/badge/-Git-F05032?style=flat-square&logo=git&logoColor=white) ![GitHub](https://img.shields.io/badge/-GitHub-181717?style=flat-square&logo=github&logoColor=white)

---

## ⚙️ Methods

1. **Stratified Train/Test Splitting:** Used `StratifiedShuffleSplit` to ensure the test set accurately represents the overall distribution of the dataset.
2. **Preprocessing Pipeline (`pipeline.pkl`):** Built using Scikit-learn's `Pipeline` and `ColumnTransformer`:
   - Handled missing numerical values with `SimpleImputer`.
   - Scaled numerical features with `StandardScaler`.
   - Encoded the categorical `ocean_proximity` column with `OneHotEncoder`.
3. **Model Evaluation (`Scripts/model_evaluation.py`):** Trained and compared four supervised regression algorithms using **Cross-Validation (`cross_val_score`)** and **RMSE (Root Mean Squared Error)**:
   - Linear Regression (`LinearRegression`)
   - Decision Tree Regressor (`DecisionTreeRegressor`)
   - Random Forest Regressor (`RandomForestRegressor`)
   - K-Nearest Neighbors Regressor (`KNeighborsRegressor`)
4. **Model Training & Inference (`Scripts/main.py`):** Selected the **Random Forest Regressor** as the final model, trained it on the preprocessed data, serialized both the model (`model.pkl`) and pipeline (`pipeline.pkl`), and generated batch predictions in `output.csv`.
5. **Web Deployment (`Scripts/web.py` & `templates/index.html`):** Loaded the saved artifacts in a Flask server to accept user inputs via an HTML form and return real-time dollar predictions.

---

## 💡 Key Insights

- **Tree Ensembles Outperform Linear Models:** House prices in California have strong non-linear dependencies (especially involving coordinates, income, and ocean proximity), making `RandomForestRegressor` significantly more accurate than simple linear regression and less prone to overfitting than a single decision tree.
- **Leakage-Free Pipelines Matter:** Combining imputation, scaling, and encoding inside a single `ColumnTransformer` pipeline guarantees identical transformations during both training and live Flask inference.
- **Capped High-End Values:** As visible in the prediction plot, actual prices cap sharply at **$500,000**, where the model also closely converges, though variance increases slightly on the most expensive edge cases.

---

## 📈 Prediction Plot

Below is the **Actual Price vs. Predicted Price** comparison (green = actual price, blue = predicted price) across the evaluated sample records:

![Actual vs Predicted House Price](prediction.png)

---

## 🚀 How to Run the Project

### 1. Clone the Repository
```bash
git clone [https://github.com/sawarnabhi/house_prediction_supervised_learning.git](https://github.com/sawarnabhi/house_prediction_supervised_learning.git)
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Evaluate Model
```bash
python Scripts/model_evaluation.py
```

### 4. Train Model & Run Batch Inference
```bash
python Scripts/main.py
```

### 5. Launch the Flask Web App
```bash
python Scripts/web.py
```

## 🏁 Result and Conclusion
- Among the four evaluated regression models, Random Forest Regressor achieved the best overall balance of accuracy and generalization. The prediction.png plot shows the predicted curve closely tracking actual price movements across California districts, and the Flask web interface makes the trained model immediately usable for interactive estimates.
