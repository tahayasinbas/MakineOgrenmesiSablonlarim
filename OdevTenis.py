import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt


Veri = pd.read_csv("odev_tenis.csv")

Outlook = Veri.iloc[:,0:1].values
Windy = Veri.iloc[:,3:4].values
Play = Veri.iloc[:,4:5].values
Humidity = Veri.iloc[:,2:3]


from sklearn import preprocessing

le = preprocessing.LabelEncoder()
ohe = preprocessing.OneHotEncoder()

Outlook[:,0] = le.fit_transform(Veri.iloc[:,0])
Windy[:,0] = le.fit_transform(Veri.iloc[:,3])
Play[:,0] = le.fit_transform(Veri.iloc[:,4])

Outlook = ohe.fit_transform(Outlook).toarray()
Windy = ohe.fit_transform(Windy).toarray()
Play = ohe.fit_transform(Play).toarray()

#YUkarıdaki işlemler daha hızlı yapmak istiyorsak
Veriler2 = Veri.apply(le.fit_transform)

#DataFrame'e çevirme 

OutlookDf = pd.DataFrame(data=Outlook,index=Veri.index,columns=["overcast","rainy","sunny"])
Windydf = pd.DataFrame(data=Windy,index=Veri.index,columns=["False","True"])
PlayDf = pd.DataFrame(data=Play,index=Veri.index,columns=["No","Yes"])

#Dumy değişkene dikkat ediyoruz

BirlesimDf = pd.concat([OutlookDf,Veri.iloc[:,1:2]],axis=1)
BirlesimDf2 = pd.concat([BirlesimDf,Windydf.iloc[:,0:1]],axis=1)
BirlesimDf3 = pd.concat([BirlesimDf2,PlayDf.iloc[:,0:1]],axis=1)


from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(BirlesimDf3.iloc[:,[0,1,3,5]],Humidity,test_size=0.33,random_state=0)


from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(x_train,y_train)

tahmin = lr.predict(x_test)


#Değişken Eleme işlemleri backward eleme yapıcağız 

import statsmodels.api as sm


X_1 = BirlesimDf3.iloc[:,[0,1,2,3,4,5]].values
X_1 = np.array(X_1,float)
model = sm.OLS(Humidity,X_1).fit()
print(model.summary())

X_1 = BirlesimDf3.iloc[:,[0,1,2,3,5]].values
X_1 = np.array(X_1,float)
model = sm.OLS(Humidity,X_1).fit()
print(model.summary())

