# Student-Performance-Prediction-Major-Project-
Machine learning project to predict student performance using study hours, attendance, and internal marks with Python (Linear Regression, Decision Tree)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
data={'Study_Hours':[2,3,4,5,6,7,8,9,10,11],
      'Attendance':[60,65,70,75,80,85,90,92,95,98],
      'Internal_Marks':[40,42,45,48,50,52,55,58,60,62],
      'Final_Score':[50,55,60,65,70,72,78,82,85,88]}
df=pd.DataFrame(data)
X=df[['Study_Hours','Attendance','Internal_Marks']]
y=df['Final_Score']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
lr=LinearRegression();lr.fit(X_train,y_train);lr_preds=lr.predict(X_test)
dt=DecisionTreeRegressor(random_state=42);dt.fit(X_train,y_train);dt_preds=dt.predict(X_test)
print("Linear Regression MSE:",mean_squared_error(y_test,lr_preds))
print("Linear Regression R²:",r2_score(y_test,lr_preds))
print("Decision Tree MSE:",mean_squared_error(y_test,dt_preds))
print("Decision Tree R²:",r2_score(y_test,dt_preds))
sample=np.array([[8,90,55]])
print("Predicted Final Score (LR):",lr.predict(sample)[0])
