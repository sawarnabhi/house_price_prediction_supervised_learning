import pandas as pd
import numpy as np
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


# 1. Load Data
housing = pd.read_csv('documents/housing.csv')

# 2. Create a Stratified test set 
housing['income_cat'] = pd.cut(housing['median_income'], 
                               bins = [0, 1.5, 3.0, 4.5, 6.0, np.inf],
                               labels = [1, 2, 3, 4, 5])

split_rate = StratifiedShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)

for train_index, test_index in split_rate.split(housing, housing['income_cat']):
    train_set = housing.loc[train_index].drop(columns = ['income_cat']) # will work on this data
    test_set = housing.loc[test_index].drop(columns = ['income_cat']) # will used to check accurasy of model
    

# 3. Separating Features & labels 
housing_features = train_set.drop(columns = ['median_house_value'])
housing_labels = train_set['median_house_value'].copy()
 
# 4.Separate list and Categorical Columns
nums_attribs = housing_features.drop(columns = ['ocean_proximity']).columns.tolist()
cat_attribs = ['ocean_proximity']

# 5. Pipelines

# Numerical Pipeline -> For numerical columns
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scalar', StandardScaler())
])

# Categorical Pipeline -> For Categorical columns
cat_pipeline = Pipeline([
    ('encoder',  OneHotEncoder(handle_unknown='ignore'))
])

# Full pipeline
full_pipeline = ColumnTransformer([
    ('nums', num_pipeline, nums_attribs),
    ('cat', cat_pipeline, cat_attribs)
])

# 6. Transform the data
housing_prepared = full_pipeline.fit_transform(housing_features)

# 7. Train the Model

def check_rmse(features_data, label_data):
    # Linear Regression Model
    lin_reg = LinearRegression()
    lin_reg.fit(features_data, label_data)
    lin_pred = lin_reg.predict(features_data)
    # lin_rmse = root_mean_squared_error(label_data, lin_pred)
    # print(f'The root mean sqaure error for the Linear Regression is {lin_rmse}')
    lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels, 
                                scoring= 'neg_root_mean_squared_error',
                                    cv = 10)
    m = pd.Series(lin_rmses).describe().loc['mean']
    print(f'The root mean sqaure error for the Linear Regression is {m}')

    # DecisionTree Model
    dec_reg = DecisionTreeRegressor()
    dec_reg.fit(features_data, label_data)
    dec_pred = dec_reg.predict(features_data)
    # dec_rmse = root_mean_squared_error(label_data, dec_pred)
    # print(f'The root mean sqaure error for the DecionTree Regression is {dec_rmse}')
    dec_rmses = -cross_val_score(dec_reg, housing_prepared, housing_labels, 
                                scoring= 'neg_root_mean_squared_error',
                                cv = 10)
    m = pd.Series(dec_rmses).describe().loc['mean']
    print(f'The root mean sqaure error for the DecisionTree Regression is {m}')

    # RandomForest Model
    ran_reg = RandomForestRegressor()
    ran_reg.fit(features_data, label_data)
    ran_pred = ran_reg.predict(features_data)
    # ran_rmse = root_mean_squared_error(label_data, ran_pred)
    # print(f'The root mean sqaure error for the RandomForest Regression is {ran_rmse}')
    ran_rmses = -cross_val_score(ran_reg, housing_prepared, housing_labels, 
                                scoring= 'neg_root_mean_squared_error',
                                    cv = 10)
    m = pd.Series(ran_rmses).describe().loc['mean']
    print(f'The root mean sqaure error for the RandomForest Regression is {m}')
    
check_rmse(housing_prepared, housing_labels)


