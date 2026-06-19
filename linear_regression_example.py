from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[1000],[1500],[2000]])
y = np.array([20,30,40])

model = LinearRegression()
model.fit(X,y)

print(model.predict([[1800]]))