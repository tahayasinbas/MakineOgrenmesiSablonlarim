#Polimal Regresyon Once Veri On isleme
#Kütüphaneler 
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt


#Oncelikle veri okuma islemei 

Maaslar = pd.read_csv("maaslar.csv")

#Burada Egitim Seviyesi Verisi Ordinal şekilde gidiyor o yüzden baştaki unvan kısmını label encoder ile cevirmeye gerek yok direk eğitim seviyesi kolonunu alıcağız

Ozellikler = Maaslar.iloc[:,1:2]
Sonuc = Maaslar.iloc[:,2:3]
X = Ozellikler.values
Y = Sonuc.values

#Veriyi sadece teste kullanıcağız o yüzden train,test,split methodunu kullanmıyacağız
#Oncelikle gorsellestirelim

plt.scatter(X,Y)

# Veri polinomsal şekilde artıyor goruldugu uzere oncelikle modeli linear regresyon ile eğitelim

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X,Y)

#Modeli gorsellestirelim

plt.plot(X,lr.predict(X))
plt.show()

#Burada verinin tam doğru tahmin edilmediğini goruyoruz simdi burada veriyi duzgun tahmin edemedi simdi polinom regrasyon deneyelim

from sklearn.preprocessing import PolynomialFeatures

#Kendimize gore ve grafige gore derece veriyoruz
pf = PolynomialFeatures(degree=4)

#Burada ozellikler icin x ve x2 ifadeleri kullandı
X_poly = pf.fit_transform(X)

lr2 = LinearRegression()

#Simdi tahminleri gorelim
lr2.fit(X_poly, Y)
tahmin = lr2.predict(X_poly)
#Burada tahminimizin başarısını görüyoruz

plt.scatter(X,Y,c="blue")
plt.plot(X,lr2.predict(X_poly))
plt.show()

#Modelin iyiligini olcmek icin kullanicigamiz R2 degeri
from sklearn.metrics import r2_score

print("Polynominal Regresyon Basarisi")
print(r2_score(Y,lr2.predict(X_poly)))
