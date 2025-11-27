# 라이브러리 및 데이터 불러오기

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
import matplotlib.pyplot as plt
import numpy as np
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터는 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.

data = pd.DataFrame(wine.data, columns=wine.feature_names)
data['target'] = wine.target

X = data.drop('target', axis=1)
y = data['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

feature_names = X.columns

def get_data():
    return X_train, X_test, y_train, y_test, feature_names


######## A 작업자 작업 수행 ########

''' 코드 작성 바랍니다 '''

######## B 작업자 작업 수행 ########

''' 코드 작성 바랍니다 '''
