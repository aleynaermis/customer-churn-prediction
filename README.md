# Customer Churn Prediction – Müşteri Kaybı Tahmini

## Projenin Amacı

Bu proje, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Ara Ödevi kapsamında hazırlanmıştır.

Projenin amacı, müşteri özelliklerini kullanarak müşterilerin aboneliklerini sonlandırıp sonlandırmayacağını tahmin etmektir.

## Veri Seti

500 müşteriden oluşan sentetik bir veri seti oluşturulmuştur.

Hedef değişken:
- 0: Müşteri kalır.
- 1: Müşteri ayrılır.

## Uygulanan Yöntemler

- Keşifsel veri analizi
- Eksik değer kontrolü
- One-Hot Encoding
- Feature Engineering
- Train, validation ve test ayrımı (%60, %20, %20)
- StandardScaler
- Makine öğrenmesi modellerinin eğitilmesi
- Model karşılaştırması ve performans değerlendirmesi

## Kullanılan Modeller

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

## Validation Sonuçları

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| KNN | 0.6600 | 0.6364 | 0.6087 | 0.6222 |
| Logistic Regression | 0.6000 | 0.5833 | 0.4565 | 0.5122 |
| Decision Tree | 0.6500 | 0.8235 | 0.3043 | 0.4444 |

## Test Sonuçları

Validation setinde en yüksek F1-score değerine sahip KNN modeli seçilmiştir.

| Metrik | Değer |
|---|---:|
| Accuracy | 0.6500 |
| Precision | 0.6222 |
| Recall | 0.6087 |
| F1-score | 0.6154 |

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Kurulum ve Çalıştırma

Python sürümü: 3.12.10

Gerekli kütüphanelerin kurulması:

```bash
pip install -r requirements.txt
```

Python dosyasının çalıştırılması:

```bash
python churn_prediction.py
```

## Proje Dosyaları

- `churn_prediction.py`: Ana Python kodu
- `customer_data.csv`: Sentetik müşteri veri seti
- `confusion_matrix.png`: Confusion Matrix grafiği
- `requirements.txt`: Gerekli Python kütüphaneleri
- `README.md`: Proje açıklaması

## Sonuç

KNN modeli, precision ve recall arasında daha iyi bir denge sağlayarak karşılaştırılan modeller arasında en yüksek F1-score değerini elde etmiştir.

Veri seti sentetik olduğundan sonuçlar gerçek müşteri davranışlarına doğrudan genellenemez.

## Hazırlayan

Aleyna Ermiş

Türkiye Yapay Zeka Akademisi – Makine Öğrenmesi Ara Ödev
