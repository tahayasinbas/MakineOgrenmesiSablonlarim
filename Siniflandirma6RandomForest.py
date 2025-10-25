#Kütüphaneler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



Veriler = pd.read_csv("veriler.csv")

#Random Forest Classifier Kullanarak cinsiyet tahmini yapıcağız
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


#Oncelik ensemble bir algoritma olduğu için yani birleşik ,kollektif algoritma
#sklearn.ensemble
from sklearn.ensemble import RandomForestClassifier
#n_estimators agac sayisi 
#criterion agaçlarda kullanıcak entropy
Rfc = RandomForestClassifier(n_estimators=10,criterion="entropy")


#Burada veriyi eğitiyoruz
Rfc.fit(x_train, y_train.ravel())

y_pred= Rfc.predict(x_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test,y_pred)
print(cm)
#Burada 6 tan doğru 7 tane yanlış bildi 