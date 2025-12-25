import pandas as pd
import numpy as np

df =  pd.read_csv(r"/home/ubuntu/Desktop/Practice/insurance.csv")


from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output = False).set_output(transform='pandas')
ohetransform = ohe.fit_transform(df[['sex', 'smoker', 'region']]) 

df = pd.concat([df, ohetransform], axis=1).drop(columns = ['sex', 'smoker', 'region'])


X = df.drop(columns = ['charges'])
y = df['charges']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)


from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)

y_predicts = lr.predict(X_test)

#ex04

from sklearn.metrics import r2_score, root_mean_squared_error

print(r2_score(y_test, y_predicts))

print(root_mean_squared_error(y_test, y_predicts))




