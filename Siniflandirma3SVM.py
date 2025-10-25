#Kütüphaneler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



Veriler = pd.read_csv("veriler.csv")

#Supported Vector Classifier Kullanarak cinsiyet tahmini yapıcağız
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


#Oncelikle kütüphaneyi import edelim

from sklearn.svm import SVC

#Burada kernel methodunu belirleyelim
#Buna göre marjin seçerek model oluşturur
#sv = SVC(kernel = 'linear')
#linearde 1 doğru 7 yanlis buldu
sv = SVC(kernel="rbf")
sv.fit(Sx_train,y_train.ravel())

y_pred= sv.predict(x_test)

#confussion matrix ile doğruluk oranına bakalım

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)