import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# 1. Adım: Veriyi doğru formatta oku (Her satır bir liste olacak şekilde)
# 'sepet.csv' dosyasındaki her satırı okuyup bir listeye atıyoruz.
transactions = []
with open('sepet.csv', 'r') as file:
    for line in file:
        # Her satırın sonundaki olası boşlukları temizle ve virgülle ayırarak listeye ekle
        sepet = line.strip().split(',')
        transactions.append(sepet)

# 'transactions' değişkeni şimdi şuna benzer bir yapıdadır:
# [['shrimp', 'almonds', 'avocado', ...], ['burgers', 'meatballs', 'eggs'], ['chutney'], ...]

# 2. Adım: TransactionEncoder ile veriyi Apriori'nin anlayacağı formata dönüştür
te = TransactionEncoder()
# fit: tüm benzersiz ürünleri öğrenir.
# transform: öğrendiği ürünlere göre True/False tablosu oluşturur.
te_ary = te.fit(transactions).transform(transactions)

# True/False dizisini, sütun isimleri ürünler olan bir DataFrame'e çevir
df = pd.DataFrame(te_ary, columns=te.columns_)

# Artık 'df' DataFrame'i Apriori algoritması için hazır!
# İlk 5 satırını ve bazı sütunları görelim:
print(df.head())

# 3. Adım: Apriori algoritmasını uygula (Örnek parametrelerle)
# min_support, bir ürün setinin ne sıklıkla geçtiğini belirten minimum eşiktir.
frequent_itemsets = apriori(df, min_support=0.01, use_colnames=True)

print("\nSık Geçen Ürün Setleri:")
print(frequent_itemsets.sort_values(by="support", ascending=False))

# 4. Adım: Birliktelik kurallarını oluştur
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("\nBirliktelik Kuralları:")
print(rules.head())