#Kütüphaneler 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Musteriler = pd.read_csv("musteriler.csv")
X = Musteriler.iloc[:,3:].values
#Burada K-meansi import ediyoruz
from sklearn.cluster import KMeans
kmean =  KMeans(n_clusters=2,init="k-means++",random_state=132)
#Veriyi kümeliyor K means Unsupervised gozetimsiz ogrenmedir egitim olmaz gruplar
#Önce gorselleştirelim
from sklearn.preprocessing import LabelBinarizer
lb = LabelBinarizer()
Y = Musteriler.iloc[:,1].values
y = lb.fit_transform(Y)
plt.scatter(X[:,0],X[:,1],c=y)
X_yeni = np.concatenate((X,y.astype(np.int64)),axis = 1)

#Şimdi veriyi k means ile kümelendirelim


kmean.fit(X_yeni)

#kümelendirdik

print(kmean.cluster_centers_)
Merkez = kmean.cluster_centers_
plt.scatter(Merkez[:,0],Merkez[:,1],c="red")
plt.show()

#Verilerin 2 özelliği bu iki kırmızı noktadan bölündü şimdi en iyi k değerlerini bulalım bunun için
#WCSS kullanıyoruz
WCSS_Degerleri =[]
for i in range(10):
    kmeans =  KMeans(n_clusters=i+1,init="k-means++",random_state=132)
    kmeans.fit(X_yeni)
    WCSS_Degerleri.append(kmeans.inertia_)
    
plt.plot(range(1,11),WCSS_Degerleri)
#Wcss değeri inetirea

#Buradaki en iyi K değeri bu plottaki elbow yani dirsek kısmına bakarak bulunur burada baktığımızda 2 ile 4 arasında diyebiliriz