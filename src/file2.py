import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import dagshub

dagshub.init(repo_owner='karthik14344', repo_name='MLOPS-Experiments-with-MLFlow', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/karthik14344/MLOPS-Experiments-with-MLFlow.mlflow")

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define the params for RF model
max_depth = 10
n_estimators = 10

# mention ur experiment name here
mlflow.set_experiment("MLOPS-Exp-1")


with mlflow.start_run():
    # Train the model
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    # Make predictions
    y_pred = rf.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Log parameters and metrics to MLflow
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("accuracy", accuracy)


    # Creating a confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png")


    # log artifacts using mlflow
    mlflow.log_artifact("confusion_matrix.png")

    # log file 
    mlflow.log_artifact("src/file1.py")

    # log tags
    mlflow.set_tags({"author": "Karthik","model": "RandomForestClassifier", "dataset": "Wine"})

    # log model
    mlflow.sklearn.log_model(rf, "random_forest_model")
    
    print(f"Accuracy: {accuracy}")