#Kütüphaneler

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import math

Reklamlar = pd.read_csv("Ads_CTR_Optimisation.csv")


#Reklamları tahmin etmeye çalışıcağız rastgelelikten

Satir = 10000
Sutun = 10
Secilenler = []
Toplam = 0
for i in range(0,Satir):
    n = random.randrange(Sutun)
    Secilenler.append(n)
    Odul = Reklamlar.values[i,n]
    Toplam = Toplam + Odul
    
#Rastgelelikten çıkan sonuçtan ödül 1288 oldu
Cevap = Reklamlar.values[:,0].sum()
#Sadece ilk satırı seçseydi rastgele seçmeseydi ödül 1703 olcaktı

plt.hist(Secilenler)
plt.show()

#Burada seçilen sayıların eşit dağıldığını görüyoruz ama gerçek hayat böyle değil

#Şimdi UCB algoritması deneyerek gözlemleyeceğiz
Tiklamalar = [0] * 10 
#Burada 10 tane secim hakkımız var o yüzden  10 tane tiklama listesi olusturduk
Odul = [0] * 10
#Burada o tikladigimiz reklamlardan kazandigimiz odul 
Secilenler2 = []
Toplam2 =  0

for nu in range(0,Satir):
    #Burada secicegimiz reklama ilk olarak 0 belirledik
    ad = 0
    #ucb degeri en yuksek olanı secmemiz lazım algoritma icin
    max_ucb = 0
    for a in range(Sutun):
        #Sırayla tıklamaların UCB degerini olcuyoruz
        if Tiklamalar[a] > 0:
            #O reklama ne kadar tıkladığını O reklamdan kazandığı odule bölüyoruz
            Deger = Odul[a]/Tiklamalar[a]
            #Deltasını hesaplayıp topluyoruz
            Delta = math.sqrt(3/2 * math.log(nu)/Tiklamalar[a])
            Ucb = Delta + Deger
        else:
            Ucb = 1000000
        if max_ucb < Ucb:
            max_ucb = Ucb
            ad = a
    Tiklamalar[ad] = Tiklamalar[ad] + 1
    Odul[ad] = Odul[ad] + Reklamlar.values[nu,ad]
    Toplam2 = Reklamlar.values[nu,ad] + Toplam2
    Secilenler2.append(ad)
            
plt.hist(Secilenler2)