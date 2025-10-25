import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

irisveri = pd.read_excel("Iris.xlsx")

X = irisveri.iloc[:,0:4]
Y = irisveri.iloc[:,4:5]
#veri kümesi düzgün dağılmış

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.33,random_state=0)

#Logistic Regresyonu deneyelim
y_train = y_train.values
y_test = y_test.values
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(random_state=0)
lr.fit(x_train,y_train.ravel())

y_pred = lr.predict(x_test)
cmlg = confusion_matrix(y_test.ravel(), y_pred)
print(cmlg)
#Bir hatalı bildi
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.33,random_state=0)

#Knn deneyelim
y_train = y_train.values
y_test = y_test.values
from sklearn.neighbors import KNeighborsClassifier
Knn = KNeighborsClassifier(n_neighbors=3,metric="euclidean")
Knn.fit(x_train, y_train.ravel())
y_pred = Knn.predict(x_test)

cmKnn = confusion_matrix(y_test, y_pred)

#Burada 2 yanlis cikti veri 


#Supported vector machinede deneyelim
from sklearn.svm import SVC

sv = SVC(kernel = "rbf")
sv.fit(x_train,y_train.ravel())

y_pred = sv.predict(x_test)

cmSvm = confusion_matrix(y_test , y_pred)

#Burada 1 yanlış çıktı

#Naive Bayes ile sınıflandıralım

from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(x_train,y_train.ravel())

y_pred = gnb.predict(x_test)

cmGNB = confusion_matrix(y_test, y_pred)

#2 tane yanlis


#desion tree ile sınıflandırlalım

from sklearn.tree import DecisionTreeClassifier

Dt = DecisionTreeClassifier(random_state=0,criterion="entropy")
Dt.fit(x_train,y_train.ravel())

y_pred = Dt.predict(x_test)

cmDt = confusion_matrix(y_test, y_pred)

#2 tane yanlis



from sklearn.ensemble import RandomForestClassifier

rfc = RandomForestClassifier(n_estimators=8,criterion="gini",random_state=0)

rfc.fit(x_train,y_train.ravel())

y_pred = rfc.predict(x_test)

cmrfc = confusion_matrix(y_test,y_pred)