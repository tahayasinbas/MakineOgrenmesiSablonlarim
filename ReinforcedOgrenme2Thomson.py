#Kütüphaneler

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import math

Reklamlar = pd.read_csv("Ads_CTR_Optimisation.csv")

#Thomson Algoritması kodu Ucb ye benzer şekilde kodlanıyor 

Satir = 10000
Sutun = 10
Secilenler = []
Toplam = 0
#Şimdi Thompson algoritması deneyerek gözlemleyeceğiz

Birler = [0] * 10
#10 tane reklamın kaçının 1 geldiğine bakıyoruz burda eğer bir gelmemişse hatalı tahmin etmişse 
#sıfırlar matrisne atıyoruz
Sifirlar = [0] * 10
for nu in range(0,Satir):
    #Burada secicegimiz reklama ilk olarak 0 belirledik
    ad = 0
    #th degeri en yuksek olanı secmemiz lazım algoritma icin
    max_th = 0
    for i in range(0,Sutun):
        rasbeta = random.betavariate(Birler[i] + 1, Sifirlar[i] + 1)
        if max_th < rasbeta:
            max_th = rasbeta
            ad = i
        #En yüksek gelen Rasbeta değerini bakıp ödülü veriyoruz
    Secilenler.append(ad)
    if Reklamlar.values[nu,ad] == 1:
        Birler[ad] = Birler[ad] + 1
        Toplam = Reklamlar.values[nu,ad] + Toplam
    else:
        Sifirlar[ad] = Sifirlar[ad] + 1
            
plt.hist(Secilenler)