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

def train_dt_model(X_train, X_test, y_train, y_test, feature_names):

    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [2, 3, 4, 5],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    base_model = DecisionTreeClassifier(random_state=42)

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_score = grid.best_score_

    print("Best hyper-parameter:", grid.best_params_)
    print("Best Score:", best_score)

    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 4))
    plt.title("Feature Importance")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(
        range(len(importances)),
        np.array(feature_names)[indices],
        rotation=45,
        ha='right'
    )
    plt.ylabel("importance")
    plt.tight_layout()
    plt.show()

    test_acc = best_model.score(X_test, y_test)
    return best_model, test_acc


######## B 작업자 작업 수행 ########

def train_xgb_model(X_train, X_test, y_train, y_test, feature_names):
   

    base_model = XGBClassifier(
        random_state=42,
        eval_metric='logloss',   
        use_label_encoder=False
    )

    param_grid = {
        'max_depth': [3, 5, 7, 9, 15],
        'learning_rate': [0.1, 0.01, 0.001],
        'n_estimators': [50, 100, 200, 300],
    }

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
    )


    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_score = grid.best_score_

    print(f"Best parameters: {grid.best_params_}")
    print(f"Best accuracy: {best_score}")

    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 4))
    plt.title("Feature Importance")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(
        range(len(importances)),
        np.array(feature_names)[indices],
        rotation=45,
        ha='right'
    )
    plt.ylabel("importance")
    plt.tight_layout()
    plt.show()

    test_acc = best_model.score(X_test, y_test)
    return best_model, test_acc
