"""Data loading, preprocessing, feature selection and Random Forest training."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from functools import partial

NUMERIC = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]


def load_data(path="titanic.csv"):
    return pd.read_csv(path).drop_duplicates()


def add_features(df):
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    return df


def train(df):
    data = add_features(df)
    X, y = data[NUMERIC + CATEGORICAL], data["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    # Fitted on training data only, so nothing leaks from the test set.
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("select", SelectKBest(partial(mutual_info_classif, random_state=42), k=8)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=6,
                                      min_samples_leaf=3, random_state=42)),
    ]).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {"Accuracy": accuracy_score(y_test, pred),
               "Precision": precision_score(y_test, pred),
               "Recall": recall_score(y_test, pred),
               "F1-score": f1_score(y_test, pred)}
    names = pipe["prep"].get_feature_names_out()
    scores = pd.DataFrame({"Feature": names, "Score": pipe["select"].scores_,
                           "Selected": pipe["select"].get_support()}
                          ).sort_values("Score", ascending=False)
    return pipe, metrics, confusion_matrix(y_test, pred), scores
