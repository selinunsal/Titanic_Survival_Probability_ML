# Titanic_Survival_Probability_ML

# 🚢 TITANIC: KADERİN ŞİFRESİ ÇÖZÜLÜYOR - ÖZNEL ANALİZ PROJESİ

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

sns.set_palette("pastel") 
plt.style.use('fivethirtyeight')

print("\n### 2. Trajedinin Kayıtları Yükleniyor...")
df = sns.load_dataset('titanic')


df['age'].fillna(df['age'].median(), inplace=True)
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)
df['fare'].fillna(df['fare'].median(), inplace=True)

columns_to_drop = ['deck', 'class', 'who', 'adult_male', 'alive', 'alone', 'embark_town']
df.drop(columns_to_drop, axis=1, inplace=True, errors='ignore')

### (Kaderi Etkileyen Faktörleri Yaratma)
# Cinsiyet
df['sex'] = df['sex'].map({'male': 0, 'female': 1}) 
# Aile Büyüklüğü
df['family_size'] = df['sibsp'] + df['parch'] + 1  
# Yalnızlık
df['is_alone'] = np.where(df['family_size'] == 1, 1, 0) 
# Biniş Limanları
df = pd.get_dummies(df, columns=['embarked'], drop_first=True) 

df.drop(['sibsp', 'parch', 'ticket', 'name'], axis=1, inplace=True, errors='ignore') 

print("Veri Hazırlığı Tamamlandı. Modelin İnceleyeceği Temel Özellikler:", df.columns.tolist())

print("\n#=====================================================#")
print("### 5. TEMEL İNSANİ ANALİZ: Kimin Yaşadığı, Neden Yaşadığı?")

# 5.1. HAYATTA KALMA ORANI
plt.figure(figsize=(7, 5))
sns.barplot(
    x='sex', 
    y='survived', 
    data=df.replace({'sex': {0: 'Erkek', 1: 'Kadın'}}), 
    errorbar=None,
    palette=['#87CEEB', '#FFB6C1'] 
)
plt.title('Hayatta Kalma Oranı: Cinsiyetin Etkisi (Kuralın Gücü)', fontsize=16)
plt.xlabel('Cinsiyet')
plt.ylabel('Hayatta Kalma Olasılığı')
plt.show()

print("**Öznel Yorum:** Bu grafik, kurtarma anındaki insani kararı gösteriyor. Kadınların kurtulma şansı (öncelikli), erkeklere göre dört kat daha yüksekti. Kader değil, kurtarma protokolü belirleyici oldu.")


# 5.2. HAYATTA KALMA ORANI
plt.figure(figsize=(8, 5))
sns.barplot(
    x='pclass', 
    y='survived', 
    data=df, 
    errorbar=None,
    palette=['#ADD8E6', '#90EE90', '#F08080'] 
)
plt.title('Hayatta Kalma Oranı: Yolcu Sınıfının Acı Gerçeği', fontsize=16)
plt.xlabel('Yolcu Sınıfı (1: Lüks Kamara, 3: En Alt Güverte)')
plt.ylabel('Hayatta Kalma Olasılığı')
plt.show()

print("**Öznel Yorum:** Bilet ücreti ve sınıf, gemideki konumunuzu belirledi. Lüks kamarada olanlar (Sınıf 1), can filikalarına daha yakındı. Bu, trajedideki sosyal uçurumu gözler önüne seriyor.")

# MAKİNE ÖĞRENİMİ: KADERİN FORMÜLÜ

### Veri Ayırma ve Ölçeklendirme
X = df.drop('survived', axis=1)
y = df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

numerical_cols = ['pclass', 'age', 'fare', 'family_size'] 
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

### Model Eğitimi (Random Forest - En Güvenilir Tahmincimiz)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
test_accuracy_rf = accuracy_score(y_test, rf_model.predict(X_test))
print("\n### 6-10. Model Eğitimi Başarıyla Tamamlandı.")
print(f"Modelimizin Tahmin Doğruluğu (Test Seti Üzerinde): %{test_accuracy_rf*100:.2f}")

### Modelin Karar Verme Mekanizması
feature_importances = pd.Series(
    rf_model.feature_importances_, index=X_train.columns
).sort_values(ascending=False)

# Grafik etiketleri için duygusal Türkçe karşılıklar
turkish_labels = {
    'sex': 'Cinsiyet (Öncelik)',
    'fare': 'Bilet Ücreti (Zenginlik)',
    'age': 'Yaş (Çocukluk/Olgunluk)',
    'pclass': 'Yolcu Sınıfı (Konum)',
    'family_size': 'Aile Büyüklüğü (Yük/Destek)',
    'is_alone': 'Yalnızlık Durumu',
    'embarked_S': 'Biniş: Southampton'
}
turkish_importances = feature_importances.rename(turkish_labels)

# Görselleştirme (Modelin Karar Haritası)
plt.figure(figsize=(10, 6))
sns.barplot(x=turkish_importances.head(5).values, y=turkish_importances.head(5).index, palette="Pastel2")
plt.title('Modelin Kalbi: Hayatta Kalmayı En Çok Etkileyen 5 Faktör', fontsize=16)
plt.xlabel('Modelin Karar Ağırlığı')
plt.ylabel('Kritik Faktör')
plt.show()
print("**Öznel Yorum:** Yapay zeka, bu trajedideki en önemli 'şartlı' değişkenleri belirledi: Cinsiyet, Bilet Ücreti ve Yaş. Hayatta kalmak bir şans oyunu değil, bu faktörlerin bileşimiydi.")
### Kişisel Tahmin Senaryosu (Örnek: 1. Sınıf, Kadın, 25 Yaş)
print("\n#=====================================================#")
print("### KADERİMİZ NE OLURDU? Kişisel Tahmin")
# Örnek Profil: Yüksek Hayatta Kalma Olasılığına Sahip Yolcu
# (Lüks bir kamara, genç/orta yaşlı bir kadın)
my_data = pd.DataFrame({'pclass': [1], 'age': [25], 'fare': [100], 'sex': [1], 'family_size': [2], 'embarked_Q': [0], 'embarked_S': [1]})
my_data['is_alone'] = np.where(my_data['family_size'] == 1, 1, 0)
my_data = my_data[X_train.columns]
my_data[numerical_cols] = scaler.transform(my_data[numerical_cols])
# Tahmin ve Olasılık Hesaplama
my_prediction_proba = rf_model.predict_proba(my_data)[0]
survival_prob = my_prediction_proba[1]

print(f"\nSeçtiğimiz Örnek Profil (Lüks Kamara, Kadın, Yüksek Ücret):")
if survival_prob > 0.5:
    print(f"**SONUÇ: BÜYÜK OLASILIKLA HAYATTA KALIRDINIZ!**")
    print(f"Modelin Güveni: %{survival_prob*100:.2f}")
else:
    print(f"**SONUÇ: NE YAZIK Kİ HAYATTA KALAMAZDINIZ!**")
    print(f"Modelin Güveni: %{(1-survival_prob)*100:.2f}")
