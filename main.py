import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np

CCT = pd.read_csv('creditcard.csv')

x = np.array(CCT.loc[:, CCT.columns != 'Class'])
y = np.array(CCT['Class'])

X_train, X_test, y_train, y_test = train_test_split(x, y)
