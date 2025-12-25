import pandas as pd

df =  pd.read_csv(r"/home/ubuntu/Desktop/Practice/insurance.csv")

df['sex'].unique()
df['smoker'].unique()
df['region'].unique()

from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output = False).set_output(transform='pandas')
ohetransform = ohe.fit_transform(df[['sex', 'smoker', 'region']]) 

df = pd.concat([df, ohetransform], axis=1).drop(columns = ['sex', 'smoker', 'region'])
print(df)

Correlation_Matrix = df.corr().round(2)
id = Correlation_Matrix["charges"].drop(labels = ['charges']).idxmax()
coffecient = Correlation_Matrix["charges"].drop(labels = ['charges']).max()

print(f"The most correlated feature with charges is {id}: {coffecient}")





