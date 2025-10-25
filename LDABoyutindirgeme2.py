#Algoritmalar benzer olduğundan Pca ile direk aynı kodları kopyalıcam
#Kütüphaneler
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt


Veriler = pd.read_csv("Wine.csv")

#Burada çok kümeli verimiz var bunu pca algoritması kullanarak daha az boyutlu hale getireceğiz

X = Veriler.iloc[:,:13].values
Y = Veriler.iloc[:,13:].values

#Burada veriler scale etmemiz lazım PCA de verileri scale etmek önemlidir

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

X = sc.fit_transform(X)


#Şimdi Verileri test,train split diye ayıralım

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(X,Y,train_size=0.8,random_state=0)

#%%Boyut indirgeme LDA Algoritması Kullanımı 

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

#Yine aynı şekil ile n_components öz nitelik sayısını düşereceğiz ama farklı olarak y hedef sütunuda vericeğiz
lda = LinearDiscriminantAnalysis(n_components=2)


#Buraya y yi de verdik çünkü lda sınıfların özelliklerinede bakar
x_train2 = lda.fit_transform(x_train,y_train)

x_test2 = lda.transform(x_test)

#%% Deneme Zamanı Classificatin proplemi olduğu için ben LogistikRegresyon Kullancam


#ilk normal boyutlu hali (13)
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(random_state=0)

lr.fit(x_train,y_train)

y_pred = lr.predict(x_test)


#LDA ile ingirgenilmiş hali 

lr.fit(x_train2,y_train)
y_pred2 = lr.predict(x_test2)

#Karşılaştırma
from sklearn.metrics import confusion_matrix,accuracy_score
print("Pcasız hali \n")
print(accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
#Normal hali full doğru buldu ama 14 tane öznitelik ile

print("PCA'li hali\n")
print(accuracy_score(y_test, y_pred2))
print(confusion_matrix(y_test, y_pred2))
#Lda halide hatasız bulda 2 tane öznitelikle büyük verilerde ve Lda avantaj sağlar