import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Okunan verileri depolamak için boş listeler oluşturalım
reviews_list = []
likes_list = []

# Dosyayı açıyoruz
with open("Restaurant_Reviews.csv", "r", encoding='utf-8') as file:
    # İlk satır olan başlığı okuyup atlıyoruz
    header = next(file)

    # Geri kalan her satır için döngüye giriyoruz
    for line in file:
        # Satırın başındaki ve sonundaki olası boşlukları temizliyoruz
        line = line.strip()
        if not line:  # Eğer satır boşsa atla
            continue

        # SATIRIN BÜTÜN SIRRI BU KISIMDA:
        # Satırı SAĞDAN başlayarak SADECE 1 kez virgülden bölüyoruz.
        # Bu, yorum ve 'liked' değerini mükemmel bir şekilde ayırır.
        parts = line.rsplit(',', 1)

        # Ayırma sonucu her zaman 2 parça olmalı (yorum ve sayı)
        if len(parts) == 2:
            review_text = parts[0]
            like_value = parts[1]
            
            reviews_list.append(review_text)
            likes_list.append(like_value)

# Topladığımız listelerden DataFrame'i oluşturuyoruz
df = pd.DataFrame({
    'Review': reviews_list,
    'Liked': likes_list
})

#%%

#Verideki noktalama işaretlerini kaldıralım bunun için re kütüphanesini kullanıcağız
import re
#Burada sub, a-z'ye kadar karakterleri ve A-Z kadar karakterlerin  ^ bu parametreyle dışındakileri at anlamına geliyor
# ve bu karakterler dışındaki noktalamalar atılıyor 
temizlenmis_yorum = re.sub("[^a-zA-Z]"," ", df.iloc[0,0])

#Verilerimize baktığımızda biz sadece duygu analizi için yapıcağımız öznetiliklerde büyük küçük önemli olmuyor
#Ama Başka durumlarda önemli bunu unutmamak lazım

#Yorumları küçük harfe çevireceğiz
kucuk_yorum = temizlenmis_yorum.lower()
Liste = kucuk_yorum.split() 

#Şimdi öznitelik seçimine hazırlamak için bir anlam ifade etmeyen kelimeleri atmamız lazım stop words gibi çünkü biz sadece verinin olumlu olumsuz olduğuna bakıcağız

import nltk

#Buradan stop wordsleri indirelim

nltk.download("stopwords")
from nltk.corpus import stopwords
#şimdi kelimeleri köklerini alıcaz eklerinden kurtulucağız makine anlaması için 

from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()
#stem ile gövdesini aldık ve eğer kelime stop wordslerin içinde değilse listeye ekledil
gerekli_kelime = [ps.stem(kelime) for kelime in Liste if not kelime in set(stopwords.words("english"))]

derlem = []
#Burada ise yukarıda dediklerimizin tamamını bütün yorumlara yaptık
for i in range(len(df)):
    yorum = re.sub("[^a-zA-Z]", " ",df.iloc[i,0])
    yorum = yorum.lower()
    yorum = yorum.split()
    yorum = [ps.stem(kelime) for kelime in yorum if not kelime in set(stopwords.words("english"))]
    yorum = " ".join(yorum)
    derlem.append(yorum)    

#%% Buraya kadar preprocessing yaptık şimdi öznitelik çıkarma yapıcağız 
#Bag of words yöntemini kullandık
from sklearn.feature_extraction.text import CountVectorizer
#Kelimelerin ne kadar geçtiğini kullancağımız için countvectorizer kullanıcağız
cv = CountVectorizer(max_features=2000)
#Öz niteliği 2000 le sınırladık 2000 tane veri getirecek
X = cv.fit_transform(derlem).toarray()
Y = df.iloc[:,1].values

#Veriyi train ve test diye düzgüncene ayarlamak zorundayız

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.20,random_state=0)


#Makine öğrenmesi algoritmasıyla tahmin yapıcağız şimdi
#Ben random forest kullanıcağım

from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=650,criterion="entropy",random_state=0)
rfc.fit(x_train,y_train)
y_pred = rfc.predict(x_test)

from sklearn.metrics import accuracy_score,confusion_matrix
cm1 = confusion_matrix(y_test, y_pred)
cm = accuracy_score(y_test, y_pred)
print(cm)

    

















