#Kütüphaneler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



Veriler = pd.read_csv("veriler.csv")

#Logistic Regresyon Kullanarak cinsiyet tahmini yapıcağız
#Degiskenlerimiz Boy,kilo,yas olucak

X = Veriler.iloc[:,1:4].values
Y = Veriler.iloc[:,4:5].values

#Simdi verileri test tran split diye ayıralım

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.33,random_state=0)

#Verileri olceklendirelim

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

Sx_train = sc.fit_transform(x_train)
Sx_test = sc.fit_transform(x_test)


#Logistik regresyon zamanı
from sklearn.linear_model import LogisticRegression
Lr = LogisticRegression(random_state=0)

#Veriyi eğit

Lr.fit(x_train,y_train.ravel())

#Sınıflandıralım tahmin edelim

Y_predict = Lr.predict(x_test)

#Confussion Matrixse Bakma 

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test.ravel(), Y_predict)