#Kütüphaneler 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Veriler = pd.read_csv("Churn_Modelling.csv")

#%% Preproccesing
#Gereksiz Verileri Atıyoruz
X = Veriler.iloc[:,3:].values


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

X[:,1] = le.fit_transform(X[:,1:2].ravel())

le2 = LabelEncoder()

X[:,2] = le2.fit_transform(X[:,2:3].ravel())

from sklearn.preprocessing import OneHotEncoder

#Bütün kolonları hetorejen yapıdakileri aynı anda değiştirmek için

from sklearn.compose import ColumnTransformer

ohe = ColumnTransformer([("ohe", OneHotEncoder(dtype="float"), [1])],remainder="passthrough")

X = ohe.fit_transform(X)

#Dumy Tuzağı için
X = X[:,1:]

#Verileri 0.1 arasında scale etmemiz lazım yapay sinir ağının anlaması için
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()


#Verileri Böldük
from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(X[:,0:11],X[:,11:12], test_size=0.3,random_state=0)

#Şimdi Sinir ağı için scale edelim
x_train = sc.fit_transform(x_train)
x_test = sc.fit_transform(x_test)

#%% Keras Kütüphanesi Kullanımı 

from keras.layers import Input
from keras.models import Sequential
from keras.layers import Dense

classifier = Sequential()
classifier.add(Input(shape=(11,))) # Giriş boyutunuzu belirtir. Burada 10 özelliğiniz olduğu varsayılır.
classifier.add(Dense(units=6, activation='relu'))
classifier.add(Dense(units=6, activation='relu'))
classifier.add(Dense(units=1, activation='sigmoid'))

# Modeli Derle (Compile)
# 'optimizer', ağırlıkları güncellemek için kullanılan algoritmadır (örneğin 'adam', 'rmsprop').
# 'loss', hatayı hesaplamak için kullanılan fonksiyondur (örneğin ikili sınıflandırma için 'binary_crossentropy').
# 'metrics', eğitim sürecini izlemek için kullanılır (örneğin 'accuracy').
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Artık 'classifier' modeliniz tanımlanmış ve derlenmiş durumda, eğitime hazır.
# Genellikle şu şekilde eğitirsiniz:
# classifier.fit(X_train, y_train, batch_size=32, epochs=100)
#batch size veriyi skotasstşk yada mini batch mi olduğunu belirlerken kullanılan algoritmadır Gradien Alçalış ve Iniş

y_train = y_train.astype("float64")
y_test = y_test.astype("float64")

classifier.fit(x_train,y_train,epochs= 40,batch_size=32)

y_pred = classifier.predict(x_test)

from sklearn.metrics import confusion_matrix

y_pred = (y_pred > 0.5).astype("float64")

    
cm = confusion_matrix(y_test, y_pred)

print(cm)
