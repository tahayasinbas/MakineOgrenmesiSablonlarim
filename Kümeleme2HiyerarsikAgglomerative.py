#Kütüphaneler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Musteriler = pd.read_csv("musteriler.csv")
X = Musteriler.iloc[:,3:].values

#Oncelikle Hiyerarsik kütüphanesini import ediceğiz sckitlearnden
#Burada biz en küçük kümden en büyük kümeye gideceğimizden AgglomerativeCLustering Kullanıcağız tam tersi için devise kullanıcağız
from sklearn.cluster import AgglomerativeClustering
Ac = AgglomerativeClustering(n_clusters=3,metric="euclidean",linkage="ward")
#Burada noktalar arası mesafeyi euclidean ile 
#Kümeler arası mesafenin ward ile hesaplanmasını istedik

Gpred = Ac.fit_predict(X)
#Burada hem eğitip hem direk tahmin etmesini sağladık

#Şimdi Grafiğini Çizelim
plt.scatter(X[Gpred == 0,0],X[Gpred==0,1],color ="red")
plt.scatter(X[Gpred == 1,0],X[Gpred==1,1],color ="blue")
plt.scatter(X[Gpred == 2,0],X[Gpred==2,1],color ="yellow")
plt.show()


#Burada dağılımlarını gördük şimdi bunların Dendogramlarını çizelim bunun için spicy kütüphanesini kullanıcağız
import scipy.cluster.hierarchy as sch
Dendegrom = sch.dendrogram(sch.linkage(X,method="ward"))
plt.show()
#Burada gruplandırmanın 4 olması iyi oldugu anlasiliyor




from sklearn.cluster import AgglomerativeClustering
Ac = AgglomerativeClustering(n_clusters=4,metric="euclidean",linkage="ward")

Gpred = Ac.fit_predict(X)
#Burada hem eğitip hem direk tahmin etmesini sağladık

#Şimdi Grafiğini Çizelim
plt.scatter(X[Gpred == 0,0],X[Gpred==0,1],color ="red")
plt.scatter(X[Gpred == 1,0],X[Gpred==1,1],color ="blue")
plt.scatter(X[Gpred == 2,0],X[Gpred==2,1],color ="yellow")
plt.scatter(X[Gpred == 3,0],X[Gpred==3,1],color ="green")
plt.show()

#%%  Kmeans ile karşılaştıralım 

from sklearn.cluster import KMeans
kmean = KMeans(n_clusters=4,init="k-means++",random_state=132)

Kpred = kmean.fit_predict(X)

#Burada Kpred ile yaptığım tahminler

#Bunun grafiğini çizelim

plt.scatter(X[Kpred == 0,0],X[Kpred==0,1],color ="red")
plt.scatter(X[Kpred == 1,0],X[Kpred==1,1],color ="blue")
plt.scatter(X[Kpred == 2,0],X[Kpred==2,1],color ="yellow")
plt.scatter(X[Kpred == 3,0],X[Kpred==3,1],color ="green")
plt.show()

#Hemen hemen benzer gruplarda sınıflandırdı
