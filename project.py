import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = 'model.pkl'
PIPELINE_FILE = 'pipeline.pkl'

def build_pipeline(nums_attribs, cat_attribs):
    # Numerical Pipeline -> For numerical columns
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scalar', StandardScaler())
    ])

    # Categorical Pipeline -> For Categorical columns
    cat_pipeline = Pipeline([
        ('OneHot',  OneHotEncoder(handle_unknown='ignore'))
    ])

    # Full pipeline
    full_pipeline = ColumnTransformer([
        ('nums', num_pipeline, nums_attribs),
        ('cat', cat_pipeline, cat_attribs)
    ])  
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    #-> lets train the model
    # 1. Load Data
    housing = pd.read_csv('documents/housing.csv')

    # 2. Create a Stratified test set 
    housing['income_cat'] = pd.cut(housing['median_income'], 
                                bins = [0, 1.5, 3.0, 4.5, 6.0, np.inf],
                                labels = [1, 2, 3, 4, 5])

    split_rate = StratifiedShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)

    for train_index, test_index in split_rate.split(housing, housing['income_cat']):
        train_set = housing.loc[train_index].drop(columns = ['income_cat'])
        test_set = housing.loc[test_index].drop(columns = ['income_cat'])
    test_set.to_csv('documents/input.csv', index = False)
        
    # 3. Separating Features & labels 
    housing_features = train_set.drop(columns = ['median_house_value'])
    housing_labels = train_set['median_house_value'].copy()
    
    # 4.Identify Numerical and Categorical Attributes
    nums_attribs = housing_features.drop(columns = ['ocean_proximity']).columns.tolist()
    cat_attribs = ['ocean_proximity']

    # 5. Build and Run Pipeline
    my_pipeline = build_pipeline(nums_attribs, cat_attribs)
    housing_prepared = my_pipeline.fit_transform(housing_features)

    # 6. Train Random Forest Model
    model = RandomForestRegressor(random_state = 42)
    model.fit(housing_prepared, housing_labels)

    # 7. Save Model & Pipeline Artifacts
    joblib.dump(model, MODEL_FILE)
    joblib.dump(my_pipeline, PIPELINE_FILE)
    print('Model is Trained! Congrats')

else:
    # --- INFERENCE PHASE ---
    model = joblib.load(MODEL_FILE)
    my_pipeline = joblib.load(PIPELINE_FILE)
    
    input_data = pd.read_csv('documents/input.csv')

    # Drop label column if present
    if 'median_house_value' in input_data.columns:
        inference_features = input_data.drop(columns=['median_house_value'])
    else:
        inference_features = input_data.copy()

    # Run Predictions
    transformed_input = my_pipeline.transform(inference_features)
    predictions = model.predict(transformed_input)

    
    # Save Results
    input_data['median_house_value_predict'] = predictions
    input_data.to_csv('documents/output.csv', index = False)
    print("Inference Complete: Predictions saved to documents/output.csv")
