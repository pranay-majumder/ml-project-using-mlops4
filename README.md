

# Experiment Tracking (Phase 1)

---

## Create Initial Folders inside `Lecture_18_Mini_Project`

Create initial folders like:

* `data`
* `models`
* `src`
* `notebooks`
* etc.

In order to track empty folders (`data`, `models`, `src`, `notebooks`) by Git, you must create a `.gitkeep` file inside each empty folder. Otherwise, empty folders will not be tracked by Git.

---

## Initialize Git Repository

```bash
git init
```

## Create one Git Repo

Add the GitHub repository as the remote:

```bash
git remote add origin https://github.com/pranay-majumder/ml-project-using-mlops4.git
```

Add all files:

```bash
git add .
```

Commit the changes:

```bash
git commit -m "Initial Commit"
```

Push the project to GitHub:

```bash
git push -u origin main
```

---

# Connect this Repo to DagsHub (MLOps Experiment Tracking)

## Steps to use DagsHub MLflow Tracking Server

DagsHub is basically a platform that allows you to track and manage your machine learning experiments using MLflow. It provides a centralized location for logging and visualizing your experiments, making it easier to collaborate with others and keep track of your work.

---

## Typical Workflow with DagsHub + MLflow

First, log in to DagsHub through your GitHub account.

The typical workflow with DagsHub + MLflow is:

1. Create your GitHub Repository and push your project/code first.
2. Connect/import that Repository to DagsHub.
3. Configure your code to use the DagsHub MLflow Tracking Server.
4. Now you can modify Parameters, train different Models, and create multiple MLflow Runs.

These Runs, Parameters, Metrics, and Artifacts are sent directly to the DagsHub MLflow Tracking Server. You do not need to do `git push` after every experiment.

For example:

```text
GitHub
  ↓
Initial project/code
  ↓
DagsHub
  ↓
MLflow Experiment
  ├── Run 1 → RF, n_estimators=100 → Accuracy=91%
  ├── Run 2 → RF, n_estimators=200 → Accuracy=93%
  └── Run 3 → RF, n_estimators=300 → Accuracy=92%
```

---

# Important: Git Push and MLflow Tracking are Separate Things

> **Git push and MLflow Tracking are separate things.**

### Git

```text
git push
```

Pushes **code/version history** to GitHub.

### MLflow

```python
mlflow.log_param()
mlflow.log_metric()
mlflow.log_artifact()
```

These send **Experiment Information** to the MLflow Tracking Server.

So you don't need to push to GitHub for every Parameter Change; you just need to track the MLflow experiments.

However, once you decide the Best model/configuration (parameters), you should commit and push the final code/configuration to GitHub.

This way, you can ensure that your Git repository contains the reproducible version of the selected model/configuration.



# Experiment Tracking (Phase 2):

----

- Write Exp 1 ---> Baseline Experiment (Notebook --> exp1_baseline_model.ipynb)

- commit and push (As we perform git push, it will autometicaly reflected on Dagshub)

- Write Exp 2 ---> (Notebook --> exp2_bow_vs_tfidf.py)

- commit and push

- Write Exp 3

- commit and push

----------

# Run DVC Pipeline for Data Versioning (Adding src)

- dvc init (Run one Time only for any Repo)

- add dvc remote (local)
  dvc remote add -d myremote D:\MLOPS\DVC_Store_Mini_Project

- Create a DVC Pipeline
  dvc.yaml and params.yaml

- dvc repro

- dvc status/git status

- git add . and git commit

- dvc push and git push

---------------

###

1. (mlops_venv) PS D:\MLOPS\Lecture_18_Mini_Project> dvc remote list
myremote        D:\MLOPS\DVC_Store_Mini_Project (default)

Basicaly if you want to use "AWS S3" as Remote Storage then at First you need to remove the Local Remote Storage.

2. (mlops_venv) PS D:\MLOPS\Lecture_18_Mini_Project> dvc remote remove myremote

3. (mlops_venv) PS D:\MLOPS\Lecture_18_Mini_Project> dvc remote list


