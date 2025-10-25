#Kütüphaneler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



Veriler = pd.read_csv("veriler.csv")

#NaiveBayes Classifier Kullanarak cinsiyet tahmini yapıcağız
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

#İmport edelim NavieBayesi
#Burada duruma göre Gaussian,Multinominal,Bernolli kullanabiliriz Lazy ALgoritma dır
#onceki verilerden tahminde bulunur defterde yazıyor nasıl yapıldığı
from sklearn.naive_bayes import GaussianNB

gnb = GaussianNB()

gnb.fit(x_train, y_train.ravel())

y_pred = gnb.predict(x_test)

#konfussion matrix ile değerlendirelim

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)