#Burada K_CrossValidation.py deki işlemleri kopyalıcağız


#1. kutuphaneler
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# veri kümesi
dataset = pd.read_csv('Social_Network_Ads.csv')
X = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, 4].values

# eğitim ve test kümelerinin bölünmesi
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)

# Ölçekleme
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# SVM
from sklearn.svm import SVC
classifier = SVC(kernel = 'rbf', random_state = 0)
classifier.fit(X_train, y_train)

# Tahminler
y_pred = classifier.predict(X_test)

#  Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)

print(cm)


#%% Grid Search ile Model Değerlendirmesi
#Grid search vereceğimiz parametrelere göre bir sürü parametreyi dener

from sklearn.model_selection import GridSearchCV
#Sonundaki Cv cross validation

#Yukarıda SVC modelini kullandık buna göre denemek istediğimiz parametreleri bir liste içinde tutucağız
parametre = [{'C':[1,2,3,4,5],"kernel":['rbf']},
             {'C':[10,3,4,5],"kernel":["poly"]}]

#Estimator kısmı kullandığımız modeli giriceğiz denemesi için
#param_gride parametreleri giriceğiz
#njobs aynı anda kaç iş yapacağı paralellik
#cv kaç cross validation çağrazlaması yapıcağımız
#scoring neye göre scorelanacağı
Gs = GridSearchCV(estimator=classifier,param_grid=parametre,cv=10,scoring="accuracy")

#Şimdi daha önce nasıl yaptıksak burada veriler fit ediceğiz
Grid_Sonuc = Gs.fit(X_train,y_train)

EniyiDeger = Grid_Sonuc.best_score_
Eniyiparametreler = Grid_Sonuc.best_params_
