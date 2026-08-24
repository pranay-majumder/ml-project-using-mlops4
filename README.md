
## Experiment Tracking:
---------------------------------------------------------------------

> Create Initial Folders inside "Lecture_18_Mini_Project"
> Initial Folder like data, models, src etc.

> git init
> Create one Git Repo
> git remote add origin https://github.com/pranay-majumder/ml-project-using-mlops4.git
> git add .
> git commit -m "Initial Commit"
> git push -u origin main



> Connect this Repo to Dagshub (Mlops Experiment Tracking)


Steps to use DagsHub MLflow Tracking Server:

Dagshub is basicaly a platform that allows you to track and manage your machine learning experiments using MLflow. It provides a centralized location for logging and visualizing your experiments, making it easier to collaborate with others and keep track of your work.
----------------------------------------------------------------

First Login to DagsHub through your GitHub account.

Typical workflow with DagsHub + MLflow
Create your GitHub Repository and Push your Project/Code first.
Connect/import that Repository to DagsHub.
Configure your Code to use the DagsHub MLflow Tracking Server.

Now you can modify Parameters, Train different Models, and Create multiple MLflow Runs.
These Runs, Parameters, Metrics, and Artifacts are Sent Directly to the DagsHub MLflow Tracking Server you do not need to do git push after every experiment.

For example:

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

But Remember:
-----------------------------------------------------------
Git push and MLflow Tracking are Separate Things.

git push → Pushes code/version history to GitHub.

mlflow.log_param(), mlflow.log_metric(), mlflow.log_artifact() → Sends Experiment Information to the MLflow Tracking Server.

So you don't need to push to GitHub for every parameter change just you need to track the MLflow experiment's.

However, once you Decide the Best model/configuration (parameter's), you should commit and push the final code/configuration to GitHub. This way, you can ensure that your Git repository contains the reproducible version of the selected model/configuration. 



