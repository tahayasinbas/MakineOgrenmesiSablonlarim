#Kütüphaneler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#Verinin okunması 
Maaslar = pd.read_csv("maaslar.csv")

#Veriyi On islemeye gerek yok RandomForest kullanıcağız standart scaler kullanmaya gerek yok zaten sayılsal verilmiş 

EgitimVerisi = Maaslar.iloc[:,1:2]
SonucVerisi = Maaslar.iloc[:,2:3]
X = EgitimVerisi.values
Y = SonucVerisi.values
Y_tek = Y.ravel()


#Simdi random forest kullanarak verileri tahmin ediceğiz 
#Burada ensemble kullandık çünkü çok fazla model kullandığı için RandomForestRegressor ensemble learningtir
from sklearn.ensemble import RandomForestRegressor

#Once modeli olusturalim
#Buradaki n_estimators bizim ne kadar karar agaci kullanmamizi seciyor
#Bu model veri setini kendince parcalara ayiracak onlara gore farklı karar agaci olusturacak 
rf_regressor = RandomForestRegressor(n_estimators=10,random_state=0) 

rf_regressor.fit(X, Y.ravel())

#ravel deyip tek boyutlu np dizisine ceviriyoruz
plt.scatter(X, Y,color = "red")


#Burada tahmin ettiriyoruz burada 10 farklı ağacdan cıkan sonuclara gore 10 agacın ortalamasını alıyor 
#ve tahmin ediyor eger cogunlugun oyuna baksaydı sınıflandırma olurdu

plt.plot(X, rf_regressor.predict(X),color = "blue")

#Karar agacindan farklı olduğunu goremek icin ornek verelim

print(rf_regressor.predict([[6.6]]))

#Normalde tek karar agacinda 10000 cikmisti oradaki degerlere gore bir secim yapıyordu burda direk tahmin yapabiliyor

deneme = X - 0.4

plt.plot(deneme,rf_regressor.predict(deneme),color = "gray")

#Modelin iyiligini olcmek icin kullanicigamiz R2 degeri
from sklearn.metrics import r2_score

print("Random Forest Basarisi")
print(r2_score(Y,rf_regressor.predict(X)))
