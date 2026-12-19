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
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score


# 1. Load Data
housing = pd.read_csv('Sample Files/housing.csv')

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

# 7. Model Evaluation
def check_rmse(features_data, label_data):
    validation_score = []
    
    #1. Linear Regression
    lin_reg = LinearRegression()
    lin_score = cross_val_score(
        estimator=lin_reg, 
        X=housing_prepared, 
        y=housing_labels, 
        cv = 5)
    validation_score.append(['Linear Regression',lin_score.mean()])

    #2. DecisionTree
    dec_reg = DecisionTreeRegressor(max_depth=3)
    dec_score = cross_val_score(
        estimator=dec_reg, 
        X=housing_prepared, 
        y=housing_labels, 
        cv = 5)
    validation_score.append(['Descision Tree',dec_score.mean()])

    #3. RandomForest
    rf_reg = RandomForestRegressor(n_estimators=201)
    rf_score = cross_val_score(
        estimator=rf_reg, 
        X=housing_prepared, 
        y=housing_labels, 
        cv = 5)
    validation_score.append(['Random Forest',rf_score.mean()])
    
    #4. KNN
    knn_reg = KNeighborsRegressor(n_neighbors=5)
    knn_score = cross_val_score(
        estimator=knn_reg, 
        X=housing_prepared, 
        y=housing_labels, 
        cv = 5)
    validation_score.append(['KNN',knn_score.mean()])
    
    scores = pd.DataFrame(validation_score, columns=['Model', 'Validation Score'])
    scores['Rank'] = scores['Validation Score'].rank(ascending=False, method='dense')
    return scores
    
# 8. Validation Scores
validation_score = check_rmse(housing_prepared, housing_labels)
print(validation_score)


