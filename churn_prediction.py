"""
Türkiye Yapay Zeka Akademisi
Makine Öğrenmesi Ara Ödev
Müşteri Ayrılma Tahmini (Customer Churn Prediction)
Hazırlayan: Aleyna Ermiş

Amaç:
    Müşterilerin abonelikten ayrılıp ayrılmayacağını makine
    öğrenmesi modelleri ile tahmin etmek ve model
    performanslarını karşılaştırmak.

Kullanılan kütüphaneler:
    - pandas: Veri hazırlama ve inceleme
    - numpy: Sentetik veri seti oluşturma
    - scikit-learn: Veri ön işleme, model eğitimi ve değerlendirme
    - matplotlib: Grafik oluşturma
    - seaborn: Confusion matrix görselleştirme

Adımlar:
    1. Sentetik müşteri veri setinin oluşturulması
    2. Veri setinin incelenmesi
    3. Eksik değer kontrolü
    4. Kategorik değişkenlerin dönüştürülmesi
    5. Öznitelik mühendisliği
    6. Train, validation ve test kümelerinin oluşturulması
    7. Sayısal değişkenlerin ölçeklendirilmesi
    8. Logistic Regression, KNN ve Decision Tree modellerinin eğitilmesi
    9. Validation performanslarının karşılaştırılması
    10. En iyi modelin test verisi ile değerlendirilmesi
    11. Sonuçların yorumlanması

Kurulum:
    pip install -r requirements.txt

Çalıştırma:
    python churn_prediction.py
"""

# Gerekli kütüphanelerin içeriye aktarılması

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Soru 2. Sentetik müşteri veri setinin oluşturulması

# Sonuçların tekrarlanabilir olması için seed belirleme
np.random.seed(42)

# Müşteri sayısı
n = 500

# Müşteri özelliklerinin oluşturulması
yas = np.random.randint(18, 71, n)
gelir = np.random.randint(20000, 100001, n)
abonelik_suresi = np.random.randint(1, 61, n)
destek_talebi_sayisi = np.random.randint(0, 11, n)

sehir = np.random.choice(
    ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"], n
)

uyelik_tipi = np.random.choice(
    ["Standart", "Premium", "Temel"], n
)

# Müşteri ayrılma olasılığının hesaplanması
churn_olasiligi = (
    0.35
    + 0.05 * destek_talebi_sayisi
    - 0.006 * abonelik_suresi
    + 0.10 * (uyelik_tipi == "Temel")
)

# Olasılık değerlerini 0 ile 1 arasında tutma
churn_olasiligi = np.clip(churn_olasiligi, 0, 1)

# Hedef değişkenin oluşturulması
# 0 = müşteri kalır, 1 = müşteri ayrılır
churn = np.random.binomial(1, churn_olasiligi)

# Pandas DataFrame oluşturulması
df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir,
    "abonelik_suresi": abonelik_suresi,
    "destek_talebi_sayisi": destek_talebi_sayisi,
    "sehir": sehir,
    "uyelik_tipi": uyelik_tipi,
    "churn": churn
})

# Veri setinin CSV dosyası olarak kaydedilmesi
df.to_csv("customer_data.csv", index=False)

print("Müşteri veri seti başarıyla oluşturuldu.")

# Soru 3. Veri setinin incelenmesi

# Veri setinin ilk 5 satırının incelenmesi
print("\nVeri setinin ilk 5 satırı:")
print(df.head())

# Veri setinin satır ve sütun sayısı
print("\nVeri setinin boyutu:")
print(df.shape)

# Sütun isimleri ve veri tiplerinin incelenmesi
print("\nVeri setinin genel bilgileri:")
df.info()

# Hedef değişkenin sınıf dağılımı
print("\nChurn sınıf dağılımı:")
print(df["churn"].value_counts())

# Hedef değişkenin yüzdesel dağılımı
print("\nChurn yüzdesel dağılımı:")
print(df["churn"].value_counts(normalize=True) * 100)

# Yorum:
# Veri seti 500 satır ve 7 sütundan oluşmaktadır.
# Müşterilerin %53.8'i kalırken %46.2'si ayrılmaktadır.
# Hedef değişkenin sınıf dağılımı dengeliye yakındır.

# Soru 4. Eksik değer kontrolü

# Her sütundaki eksik değer sayısının hesaplanması
print("\nEksik değer sayıları:")
print(df.isnull().sum())

# Toplam eksik değer sayısının hesaplanması
toplam_eksik = df.isnull().sum().sum()

print(f"\nToplam eksik değer sayısı: {toplam_eksik}")

# Eksik değer durumunun kontrol edilmesi
if toplam_eksik == 0:
    print("Veri setinde eksik değer bulunmamaktadır.")
else:
    print("Veri setinde eksik değer bulunmaktadır.")

# Yorum:
# Veri setinde eksik değer bulunmadığından
# doldurma veya silme işlemi uygulanmamıştır.

# Soru 5. Kategorik değişkenlerin One-Hot Encoding ile dönüştürülmesi

# Kategorik sütunların belirlenmesi
kategorik_sutunlar = ["sehir", "uyelik_tipi"]

# One-Hot Encoding uygulanması
df_encoded = pd.get_dummies(
    df,
    columns=kategorik_sutunlar,
    drop_first=True,
    dtype=int
)

# Dönüşüm sonrası veri setinin incelenmesi
print("\nOne-Hot Encoding sonrası ilk 5 satır:")
print(df_encoded.head())

print("\nDönüşüm sonrası veri setinin boyutu:")
print(df_encoded.shape)

print("\nDönüşüm sonrası sütun isimleri:")
print(df_encoded.columns.tolist())

# Yorum:
# Şehir ve üyelik tipi değişkenlerine One-Hot Encoding uygulanmıştır.
# Sütun sayısı 7'den 11'e yükselmiştir.
# Ankara ve Premium referans kategori olarak bırakılmıştır.

# Soru 7. Öznitelik mühendisliği (Feature Engineering)

# Abonelik süresinin yıl cinsinden hesaplanması
df_encoded["abonelik_yili"] = (
    df_encoded["abonelik_suresi"] / 12
).round(2)

# Destek talebi olup olmadığının belirlenmesi
# 0 = destek talebi yok, 1 = destek talebi var
df_encoded["destek_talebi_var_mi"] = (
    df_encoded["destek_talebi_sayisi"] > 0
).astype(int)

# Yeni özniteliklerin incelenmesi
print("\nÖznitelik mühendisliği sonrası ilk 5 satır:")

print(df_encoded[[
    "abonelik_suresi",
    "abonelik_yili",
    "destek_talebi_sayisi",
    "destek_talebi_var_mi"
]].head())

print("\nÖznitelik mühendisliği sonrası veri setinin boyutu:")
print(df_encoded.shape)

# Yorum:
# Abonelik süresi yıl cinsinden hesaplanmıştır.
# Destek talebi olup olmadığını gösteren ikili değişken oluşturulmuştur.
# Yeni öznitelikler ile sütun sayısı 11'den 13'e yükselmiştir.

# Soru 8. Train, validation ve test kümelerinin oluşturulması

# Bağımsız değişkenlerin ve hedef değişkenin ayrılması
# abonelik_yili aynı bilgiyi tekrar ettiği için modele dahil edilmemiştir
X = df_encoded.drop(columns=["churn", "abonelik_yili"])
y = df_encoded["churn"]

# İlk aşama: %80 train-validation, %20 test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# İkinci aşama: %60 train, %20 validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# Veri kümelerinin boyutlarının incelenmesi
print("\nVeri kümelerinin boyutları:")
print(f"X_train: {X_train.shape}")
print(f"X_val: {X_val.shape}")
print(f"X_test: {X_test.shape}")

# Her veri kümesindeki hedef değişken dağılımı
print("\nTrain sınıf dağılımı (%):")
print(y_train.value_counts(normalize=True) * 100)

print("\nValidation sınıf dağılımı (%):")
print(y_val.value_counts(normalize=True) * 100)

print("\nTest sınıf dağılımı (%):")
print(y_test.value_counts(normalize=True) * 100)

# Yorum:
# Veri seti %60 train, %20 validation ve %20 test olarak ayrılmıştır.
# Stratify kullanılarak hedef değişkenin sınıf dağılımı korunmuştur.

# Soru 6. Sayısal değişkenlerin ölçeklendirilmesi
# Veri sızıntısını önlemek için Soru 8'den sonra uygulanmıştır.

# Ölçeklendirilecek sayısal sütunların belirlenmesi
sayisal_sutunlar = [
    "yas",
    "gelir",
    "abonelik_suresi",
    "destek_talebi_sayisi"
]

# StandardScaler nesnesinin oluşturulması
standard_scaler = StandardScaler()

# Veri kümelerinin kopyalanması ve sayısal tiplerin düzenlenmesi
X_train_standard = X_train.astype(float).copy()
X_val_standard = X_val.astype(float).copy()
X_test_standard = X_test.astype(float).copy()

# Ölçekleyicinin yalnızca eğitim verisi üzerinde öğrenilmesi
X_train_standard[sayisal_sutunlar] = (
    standard_scaler.fit_transform(X_train[sayisal_sutunlar])
)

# Validation verisine aynı dönüşümün uygulanması
X_val_standard[sayisal_sutunlar] = (
    standard_scaler.transform(X_val[sayisal_sutunlar])
)

# Test verisine aynı dönüşümün uygulanması
X_test_standard[sayisal_sutunlar] = (
    standard_scaler.transform(X_test[sayisal_sutunlar])
)

# Ölçeklendirme öncesi ve sonrası değerlerin incelenmesi
print("\nÖlçeklendirme öncesi ilk 5 satır:")
print(X_train[sayisal_sutunlar].head())

print("\nÖlçeklendirme sonrası ilk 5 satır:")
print(X_train_standard[sayisal_sutunlar].head())

# Ölçeklendirme sonuçlarının kontrol edilmesi
print("\nÖlçeklendirme sonrası ortalama:")
print(X_train_standard[sayisal_sutunlar].mean().round(4))

print("\nÖlçeklendirme sonrası standart sapma:")
print(X_train_standard[sayisal_sutunlar].std(ddof=0).round(4))

# Yorum:
# Sayısal değişkenlere StandardScaler uygulanmıştır.
# Eğitim verisinin ortalaması 0, standart sapması 1 olmuştur.
# Veri sızıntısını önlemek için scaler yalnızca train verisinde eğitilmiştir.

# Soru 9. Makine öğrenmesi modellerinin eğitilmesi

# 9.1. Logistic Regression modelinin oluşturulması
log_reg = LogisticRegression(
    alpha=1.0,
    l1_ratio=0.0,
    max_iter=1000
)

# Logistic Regression modelinin eğitilmesi
log_reg.fit(X_train_standard, y_train)

print("\nLogistic Regression modeli eğitildi.")


# 9.2. KNN modelinin oluşturulması
knn = KNeighborsClassifier(n_neighbors=11)

# KNN modelinin eğitilmesi
knn.fit(X_train_standard, y_train)

print("KNN modeli eğitildi.")


# 9.3. Decision Tree modelinin oluşturulması (Bonus)
tree_clf = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# Decision Tree modelinin eğitilmesi
tree_clf.fit(X_train, y_train)

print("Decision Tree modeli eğitildi.")

# Soru 10. Modellerin karşılaştırılması ve en iyi modelin seçilmesi

# Validation verisi üzerinde tahmin yapılması
y_val_log_reg = log_reg.predict(X_val_standard)
y_val_knn = knn.predict(X_val_standard)
y_val_tree = tree_clf.predict(X_val)

# Model tahminlerinin bir sözlükte saklanması
tahminler = {
    "Logistic Regression": y_val_log_reg,
    "KNN": y_val_knn,
    "Decision Tree": y_val_tree
}

# Performans metriklerinin hesaplanması
sonuclar = []

for model_adi, tahmin in tahminler.items():
    sonuclar.append({
        "Model": model_adi,
        "Accuracy": accuracy_score(y_val, tahmin),
        "Precision": precision_score(y_val, tahmin, zero_division=0),
        "Recall": recall_score(y_val, tahmin, zero_division=0),
        "F1-score": f1_score(y_val, tahmin, zero_division=0)
    })

# Sonuçların DataFrame olarak oluşturulması
validation_sonuclari = pd.DataFrame(sonuclar)

# Modellerin F1-score değerine göre sıralanması
validation_sonuclari = validation_sonuclari.sort_values(
    by="F1-score",
    ascending=False
).reset_index(drop=True)

print("\nValidation seti model karşılaştırma sonuçları:")
print(validation_sonuclari.round(4).to_string(index=False))

# En iyi modelin seçilmesi
en_iyi_model = validation_sonuclari.loc[0, "Model"]

print(f"\nEn iyi model: {en_iyi_model}")

# Seçilen model ile test verisi üzerinde tahmin yapılması
if en_iyi_model == "Logistic Regression":
    y_test_pred = log_reg.predict(X_test_standard)

elif en_iyi_model == "KNN":
    y_test_pred = knn.predict(X_test_standard)

else:
    y_test_pred = tree_clf.predict(X_test)

print("\nSeçilen model ile test tahminleri tamamlandı.")

# Yorum:
# KNN modeli 0.6222 ile en yüksek F1-score değerine ulaşmıştır.
# Decision Tree yüksek precision ancak düşük recall göstermiştir.
# KNN, precision ve recall arasında daha iyi bir denge sağlamıştır.
# Bu nedenle test değerlendirmesi için KNN modeli seçilmiştir.

# Soru 11. Test performansının değerlendirilmesi

# 11.1. Test performans metriklerinin hesaplanması
test_accuracy = accuracy_score(y_test, y_test_pred)

test_precision = precision_score(
    y_test, y_test_pred, zero_division=0
)

test_recall = recall_score(
    y_test, y_test_pred, zero_division=0
)

test_f1 = f1_score(
    y_test, y_test_pred, zero_division=0
)

# Test sonuçlarının yazdırılması
print(f"\n{en_iyi_model} modeli test sonuçları:")
print(f"Accuracy: {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1-score: {test_f1:.4f}")


# 11.2. Confusion Matrix oluşturulması
cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)


# 11.3. Confusion Matrix görselleştirilmesi
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Kalır (0)", "Ayrılır (1)"],
    yticklabels=["Kalır (0)", "Ayrılır (1)"]
)

plt.title(f"{en_iyi_model} - Confusion Matrix")
plt.xlabel("Tahmin Edilen Sınıf")
plt.ylabel("Gerçek Sınıf")

plt.tight_layout()

# Grafiğin dosya olarak kaydedilmesi
plt.savefig("confusion_matrix.png", dpi=300)

plt.show()

# Yorum:
# KNN modeli test verisinde %65 doğruluk elde etmiştir.
# 100 müşteriden 65'i doğru, 35'i yanlış tahmin edilmiştir.
# Ayrılan 46 müşterinin 28'i doğru tespit edilmiştir.
# Validation ve test sonuçlarının birbirine yakın olduğu görülmüştür.

# Soru 12. Genel sonuç ve model performansının yorumlanması

print("\nGENEL SONUÇ VE DEĞERLENDİRME")

print(f"En başarılı model: {en_iyi_model}")

print(
    "KNN modeli, validation setinde 0.6222 F1-score "
    "değeri ile diğer modellerden daha başarılı olmuştur."
)

print(
    "Precision ve recall arasında daha iyi bir denge "
    "sağladığı için KNN modeli seçilmiştir."
)

print(
    f"Test setinde %{test_accuracy * 100:.2f} doğruluk "
    f"ve {test_f1:.4f} F1-score elde edilmiştir."
)

print(
    "Validation ve test sonuçlarının birbirine yakın olması, "
    "modelin benzer performans gösterdiğini ortaya koymaktadır."
)

print(
    "Veri seti sentetik olarak oluşturulduğundan sonuçlar "
    "gerçek müşteri davranışlarına doğrudan genellenemez."
)

print(
    "Model performansı hiperparametre optimizasyonu "
    "ve daha kapsamlı veri kullanımı ile geliştirilebilir."
)
