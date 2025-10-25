#Kütüphaneler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#Verinin okunması 
Maaslar = pd.read_csv("maaslar.csv")

#Veriyi On islemeye gerek yok KararAgaci kullanıcağız standart scaler kullanmaya gerek yok zaten sayılsal verilmiş 

EgitimVerisi = Maaslar.iloc[:,1:2]
SonucVerisi = Maaslar.iloc[:,2:3]

#Karar agacı kullanarak veriler hakkında tahmin yaptırıcağız 

from sklearn.tree import DecisionTreeRegressor

r_dt = DecisionTreeRegressor(random_state=0)
#Veriyi sınıflandırsın karar agaci seklinde
r_dt.fit(EgitimVerisi,SonucVerisi)

plt.scatter(EgitimVerisi.values,SonucVerisi.values,color = "red")
plt.plot(EgitimVerisi.values,r_dt.predict(EgitimVerisi))


#Burada veriyi tahmin ettirdik şimdi modelin eksikliklerine bakalım

print(r_dt.predict([[6.6]]))

#Burada veri 6.6 aralığında 10000 tahmin etti aslında tahmin etmedi o bölgeye gelen verilerin ortalaması yada onu gecirdi bu yüzden tahmin etmedi bi nevi sınıflandırdı

#Modelin iyiligini olcmek icin kullanicigamiz R2 degeri
from sklearn.metrics import r2_score

print("Karar Agaci Basarisi")
print(r2_score(SonucVerisi,r_dt.predict(EgitimVerisi)))

#1 verdi ama aldanmamak lazım karar ağacı verileri tahmin ederken olan sonuclara gore tahmin eder