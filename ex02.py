import pandas as pd

df =  pd.read_csv(r"/home/ubuntu/Desktop/Practice/insurance.csv")


from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output = False).set_output(transform='pandas')
ohetransform = ohe.fit_transform(df[['sex', 'smoker', 'region']]) 

df = pd.concat([df, ohetransform], axis=1).drop(columns = ['sex', 'smoker', 'region'])


X = df.drop(columns = ['charges'])
y = df['charges']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

print(f"The shape of the training data is: {X_train.shape}")
print(f"The shape of the testing data is: {X_test.shape}")




















