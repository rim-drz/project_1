
import sys
import pandas as pd

try:
    df =  pd.read_csv(r"/home/ubuntu/Desktop/Practice/insurance.csv")

except FileNotFoundError:
    print("insurance.csv file doesn't exist!")
    sys.exit()

print(df.head())
print(df.dtypes)
print(df.isnull().sum())

