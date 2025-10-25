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

#Svr aykırı verilere duyarlı olduğu için verileri önce standart hale çevireceğiz

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_olcekli = sc.fit_transform(X)

sc2 = StandardScaler()

#Y_olcekli = sc2.fit_transform(Y)
#Burada np.ravel kullanmamız gerekir çünkü veriyi tek boyutlu numpy dizisi göstermek için yukarıdaki ornek 2 boyutlu sekilde gosterir bunu tek boyuta indirmemiz gerekir
Y_olcekli = np.ravel(sc2.fit_transform(Y.reshape(-1,1)))

#!!!!!!!!! Modellerde genelde Y tek boyutlu olarak çıktı verir X değişkenli olduğundan 2 boyutlu numpy dizisidir (Bencede Mantıklı)
#Svm kullanımı 

from sklearn.svm import SVR

sr = SVR(kernel="rbf")
sr.fit(X_olcekli,Y_olcekli)

plt.scatter(X_olcekli, Y_olcekli,color= "red")
plt.plot(X_olcekli, sr.predict(X_olcekli))

#Modelin iyiligini olcmek icin kullanicigamiz R2 degeri
from sklearn.metrics import r2_score

print("Supported Vektor Regression Basarisi")
print(r2_score(Y_olcekli,sr.predict(X_olcekli)))
