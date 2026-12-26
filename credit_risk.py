from pyexpat import model

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,roc_auc_score,confusion_matrix


data=pd.read_csv("credit_risk_dataset.csv")

X=data.drop("default",axis=1)
y=data["default"]



x_train,x_test,y_train,y_test=train_test_split(X,y,
                                               test_size=0.2,
                                               random_state=42,
                                               stratify=y)


model=LogisticRegression(max_iter=1000)

model.fit(x_train,y_train)

prediction=model.predict(x_test)
probabilties=model.predict_proba(x_test)[:,1]



accuracy=accuracy_score(y_test,prediction)
roc_auc=roc_auc_score(y_test,probabilties)
cm=confusion_matrix(y_test,prediction)

mlflow.set_experiment("Credit_Risk_Evaluation")
with mlflow.start_run() as run:
    mlflow.log_param("model","Logistic model")
    mlflow.log_param("test-size",0.2)
    mlflow.log_param("random_state",42)
    mlflow.log_metric("accuracy",accuracy)
    mlflow.log_metric("roc_auc score",roc_auc)
    mlflow.sklearn.log_model(model,artifact_path="credit_risk_model")


print("Model training completed")
print("Training data",len(x_train))
print("Testing data",len(x_test))
print(f"Accuracy:{accuracy:.4f}")
print("Roc_auc_score:",roc_auc)
print("Confusion matrix:")
print(cm)
print("RunId:",run.info.run_id)