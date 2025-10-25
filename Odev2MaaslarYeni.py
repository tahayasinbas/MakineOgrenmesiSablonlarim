#Kütüphaneler 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


MaaslarYeni = pd.read_csv("maaslar_yeni.csv")

Maaslar = MaaslarYeni.iloc[:,5:]
Y = Maaslar.values
X = MaaslarYeni.iloc[:,[0,2,3,4]]

#P value e gore degiskenlerin degerlendirilmesi

import statsmodels.api as sm

X_1 = MaaslarYeni.iloc[:,[2,3,4]]
X_1  = np.array(X_1,float)

Model = sm.OLS(Y,X_1).fit()
print(Model.summary())

#Burada backward elimanition kullanıcağız en kötü p valuyu atıcağız

X_1 = MaaslarYeni.iloc[:,[2,4]]
X_1  = np.array(X_1,float)

Model = sm.OLS(Y,X_1).fit()
print(Model.summary())

#Burada bizim sv yani significant valuedan daha düşük p değeri kalmadı işlemlerimize burdan devam ediceğiz
X_1 = MaaslarYeni.iloc[:,2]
X_1  = np.array(X_1,float)

Model = sm.OLS(Y,X_1).fit()
print(Model.summary())


X_yeni = MaaslarYeni.iloc[:,2:3]


#LinearRegresyon modeli 
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_yeni,Y.ravel())

Tahminler = lr.predict(X_yeni)


#Polynomial Regresyon
from sklearn.preprocessing import PolynomialFeatures

pl = PolynomialFeatures(degree=3)

X_poly = pl.fit_transform(X_yeni)

lr2 = LinearRegression()

lr2.fit(X_poly,Y.ravel())

TahminPoly = lr2.predict(X_poly)

#SVR supportted vector learning 

from sklearn.svm import SVR
#Bunu kullanmadan once veriyi standart scaler haline getirmeliyiz cunku SVR aykırı değerlere duyorlu bir regresyondur
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_olcekli = sc.fit_transform(X_yeni)
Y_olcekli = sc.fit_transform(Y)

sr = SVR(kernel="rbf")

sr.fit(X_olcekli,Y_olcekli.ravel())

TahminSr = sr.predict(X_olcekli)


#Karar agacinda bakalim 

from sklearn.tree import DecisionTreeRegressor

Dt_r = DecisionTreeRegressor(random_state=0)


Dt_r.fit(X_yeni, Y.ravel())

TahminDct = Dt_r.predict(X_yeni)

#Simdi ise RandomForestta bakalim

from sklearn.ensemble import RandomForestRegressor

Rf = RandomForestRegressor(n_estimators=10,random_state=0)

Rf.fit(X_yeni, Y.ravel())

TahminRf = Rf.predict(X_yeni)



##Yontemleri R2 yontemiyle degerlendirme 

from sklearn.metrics import r2_score
print("--------------------------------\n")
print("Linear Regresyon R2 degeri\n")
print(r2_score(Y.ravel(), Tahminler))


print("Polynomial Regresyon R2 degeri \n")
print(r2_score(Y.ravel(),TahminPoly))

print("Supported Vektor Regression R2 degeri \n")
print(r2_score(Y_olcekli.ravel(), TahminSr))

print("KararAgaci Degeri \n" )
print(r2_score(Y.ravel(),TahminDct))

print("Random Forest R2 degeri \n")
print(r2_score(Y.ravel(),TahminRf))
