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
        test_set = housing.loc[test_index].drop(columns = ['income_cat'])
        test_set.to_csv('documents/input.csv', index = False)
        housing = housing.loc[train_index].drop(columns = ['income_cat'])
        
    # 3. Separating Features & labels 
    housing_features = housing.drop(columns = ['median_house_value'])
    housing_labels = housing['median_house_value'].copy()
    
    # 4.Separate list and Categorical Columns
    nums_attribs = housing_features.drop(columns = ['ocean_proximity']).columns.tolist()
    cat_attribs = ['ocean_proximity']
    
    my_pipeline = build_pipeline(nums_attribs, cat_attribs)
    housing_prepared = my_pipeline.fit_transform(housing_features)
    
    model = RandomForestRegressor(random_state = 42)
    model.fit(housing_prepared, housing_labels)
    
    joblib.dump(model, MODEL_FILE)
    joblib.dump(my_pipeline, PIPELINE_FILE)
    print('Model is Trained! Congrats')

else:
    #Lets do inference
    model = joblib.load(MODEL_FILE)
    my_pipeline = joblib.load(PIPELINE_FILE)
    
    input_data = pd.read_csv('documents/input.csv')
    
    transformed_input = my_pipeline.transform(input_data)
    predict = model.predict(transformed_input)
    input_data['median_house_value_predict'] = predict
    
    input_data.to_csv('documents/output.csv', index = False)
    print('Inference is Complete, Result is saved to output.csv')