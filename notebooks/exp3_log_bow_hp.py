
## Experiment 3
## ----------------------------------------------------------------------

# Hyperparameter tuning

import mlflow
import mlflow.sklearn
import pandas as pd
import re
import string
import dagshub

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# MLflow + DagsHub
mlflow.set_tracking_uri("https://dagshub.com/pranay-majumder/ml-project-using-mlops4.mlflow")
dagshub.init(repo_owner="pranay-majumder", repo_name="ml-project-using-mlops4", mlflow=True)


# Load data
df = pd.read_csv(
    "https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv"
).drop(columns=["tweet_id"])


# Text preprocessing
def lemmatization(text):
    lemmatizer = WordNetLemmatizer()
    return " ".join([lemmatizer.lemmatize(word) for word in text.split()])


def remove_stop_words(text):
    stop_words = set(stopwords.words("english"))
    return " ".join([word for word in str(text).split() if word not in stop_words])


def removing_numbers(text):
    return "".join([char for char in text if not char.isdigit()])


def lower_case(text):
    return " ".join([word.lower() for word in text.split()])


def removing_punctuations(text):
    text = re.sub("[%s]" % re.escape(string.punctuation), " ", text)
    return re.sub(r"\s+", " ", text.replace("؛", "")).strip()


def removing_urls(text):
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def normalize_text(df):
    df["content"] = df["content"].apply(lower_case)
    df["content"] = df["content"].apply(remove_stop_words)
    df["content"] = df["content"].apply(removing_numbers)
    df["content"] = df["content"].apply(removing_punctuations)
    df["content"] = df["content"].apply(removing_urls)
    df["content"] = df["content"].apply(lemmatization)
    return df


# Preprocess data
df = normalize_text(df)
df = df[df["sentiment"].isin(["happiness", "sadness"])].copy()
df["sentiment"] = df["sentiment"].replace({"sadness": 0, "happiness": 1})


# Vectorization
X = CountVectorizer().fit_transform(df["content"])
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# MLflow experiment
mlflow.set_experiment("LoR Hyperparameter Tuning")


# Hyperparameter grid
param_grid = {"C": [0.1, 1, 10], "penalty": ["l1", "l2"], "solver": ["liblinear"]}


# Parent run
with mlflow.start_run(run_name="Logistic_Regression_BoW"):

    # GridSearchCV
    # Use F1 Score to select the best hyperparameter combination and retrain that Best Model.
    grid_search = GridSearchCV(
        LogisticRegression(), param_grid, cv=5, scoring="f1",
        n_jobs=-1, return_train_score=True
    )
    grid_search.fit(X_train, y_train)

    # Log every GridSearchCV combination as child run
    results = grid_search.cv_results_

    for i, params in enumerate(results["params"]):

        with mlflow.start_run(run_name=f"Child_Run_{i+1}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("mean_test_score", results["mean_test_score"][i])
            mlflow.log_metric("std_test_score", results["std_test_score"][i])
            mlflow.log_metric("mean_train_score", results["mean_train_score"][i])
            mlflow.log_metric("std_train_score", results["std_train_score"][i])
            mlflow.log_metric("rank_test_score", results["rank_test_score"][i])

    # Best model
    best_model = grid_search.best_estimator_ ## Best Model
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_ ## "f1 Score"

    # Test evaluation
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Log best model details in parent run
    mlflow.log_params(best_params)
    mlflow.log_metric("best_cv_f1_score", best_score)

    # metric of Test Data
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_f1_score", f1)

    # Log notebook and best model
    mlflow.log_artifact(__file__)

    mlflow.sklearn.log_model(best_model, "model")

    print("Best Params:", best_params)
    print("Best CV F1:", best_score)
    print("Test Accuracy:", accuracy)
    print("Test Precision:", precision)
    print("Test Recall:", recall)
    print("Test F1:", f1)