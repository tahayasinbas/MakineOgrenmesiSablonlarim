# Kutuphaneler

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

Veri = pd.read_csv("veriler.csv")

C = Veri.iloc[:,4:5].values
C[:,0]


from sklearn import preprocessing
le = preprocessing.LabelEncoder()
C[:,0] = le.fit_transform(Veri.iloc[:,4])
print(C)


ohe = preprocessing.OneHotEncoder()
C = ohe.fit_transform(C).toarray()



Ulke = Veri.iloc[:,0:1].values
Ulke[:,0] = le.fit_transform(Veri.iloc[:,0])
Ulke = ohe.fit_transform(Ulke).toarray()


Ulkedf = pd.DataFrame(data=Ulke, columns=["fr","tr","us"],index=Veri.index)
Cinsiyetdf = pd.DataFrame(data=C, columns=["e","k"],index=Veri.index)


S1 = pd.concat([Ulkedf,Veri.iloc[:,1:4]],axis=1)
S2 = pd.concat([S1,Cinsiyetdf],axis=1)


Cinsiyetdf2 = pd.DataFrame(data=C[:,0:1],columns = ["Cinsiyet"],index=Veri.index)
S3 = pd.concat([S1,Cinsiyetdf2],axis=1)


from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(S1,Cinsiyetdf2,test_size=0.33,random_state=0)


sc = preprocessing.StandardScaler()
X_train = sc.fit_transform(x_train)
X_test = sc.transform(x_test)


from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(x_train,y_train)

tahmin = lr.predict(x_test)



#%%
#Bu sefer Boyu tahmin etmeye çalışacağız

boysutun = S3.iloc[:,3:4].values
ilktaraf = S3.iloc[:,0:3]
sontaraf = S3.iloc[:,4:]

birlesim = pd.concat([ilktaraf,sontaraf],axis=1)

X_train,X_test,Y_train,Y_test = train_test_split(birlesim,boysutun,test_size=0.33,random_state=0)

lr.fit(X_train,Y_train)

Boytahmin = lr.predict(X_test)


#Backward elimination geriye doğru eleme burada değişkenleri elicez modele etkilerine göre 
#Oncelikle stats.models api kütüphanesini import etmemiz gerekicek

import statsmodels.api as sm

#şimdi ise normalde bizim linear regresyonda b0 sabit değerleri eklemiyorduk şimdi sisteme entegre ediceğiz

X = np.append(arr = np.ones((22,1)).astype(int),values=birlesim,axis=1)

#X Listemizi oluşturduk şimdi backward elimination kullanıcağız

X_1 = birlesim.iloc[:,[0,1,2,3,4,5]].values
X_1 = np.array(X_1,float)

#simdi modeli Sl değerlerine göre backward elimination kullanma

model = sm.OLS(boysutun,X_1).fit()
print(model.summary())

#x4p-degeri yuksek olduğundan çıkartıyoruz

X_1 = birlesim.iloc[:,[0,1,2,3,5]].values
X_1 = np.array(X_1,float)

model = sm.OLS(boysutun,X_1).fit()
print(model.summary())

#son olarak x5 i çıkartıyoruz


X_1 = birlesim.iloc[:,[0,1,2,3]].values
X_1 = np.array(X_1,float)

model = sm.OLS(boysutun,X_1).fit()
print(model.summary())


















