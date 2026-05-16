"""
ADIM 1: Veri Yükleme ve Ön İşleme
===================================
Bu script veri setini yükler, temizler ve BERT için hazırlar.

Çalıştırma: python step1_preprocess.py
"""

import pandas as pd
import numpy as np
import re
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────
# 1. VERİ SETİ YÜKLEME
# ─────────────────────────────────────────

DATA_PATH = "data/TurkishSMSCollection.csv"
OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("ADIM 1: Veri Yükleme ve Ön İşleme")
print("=" * 60)

df = pd.read_csv(DATA_PATH, sep=";")
print(f"\n✅ Veri seti yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
print(f"\nSütunlar: {df.columns.tolist()}")
print(f"\nSınıf dağılımı:\n{df['GroupText'].value_counts()}")

# ─────────────────────────────────────────
# 2. TEMİZLEME
# ─────────────────────────────────────────

def clean_text(text):
    """SMS metnini temizler."""
    if not isinstance(text, str):
        return ""
    # Fazla boşlukları temizle
    text = re.sub(r'\s+', ' ', text).strip()
    # Çok uzun metinleri kırp (BERT max 512 token)
    return text[:400]

df = df.dropna(subset=["Message", "GroupText"])
df["Message"] = df["Message"].apply(clean_text)
df = df[df["Message"].str.len() > 2]

# Etiket: Spam=1, Normal=0
df["label"] = df["GroupText"].apply(lambda x: 1 if x.strip() == "Spam" else 0)

print(f"\n✅ Temizleme sonrası: {df.shape[0]} satır")
print(f"   Spam  : {df['label'].sum()}")
print(f"   Normal: {(df['label']==0).sum()}")

# ─────────────────────────────────────────
# 3. META-VERİ ÖZELLİKLERİ ÇIKARIMI
# ─────────────────────────────────────────

def extract_meta_features(text):
    """
    SMS metninden istatistiksel meta-özellikler çıkarır.
    Bunlar CNN-BiLSTM'e 2. kanal olarak girecek.
    """
    features = {}
    features["length"] = len(text)
    features["word_count"] = len(text.split())
    features["url_present"] = int(bool(re.search(r'http[s]?://|www\.', text, re.I)))
    features["special_char"] = len(re.findall(r'[!@#$%^&*()_+=\[\]{};\':"\\|,.<>/?]', text))
    features["digit_count"] = len(re.findall(r'\d', text))
    features["upper_ratio"] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    features["avg_word_len"] = np.mean([len(w) for w in text.split()]) if text.split() else 0
    # Karakter manipülasyonu belirteci (harf-rakam karışımı kelimeler)
    features["char_manip"] = int(bool(re.search(r'[a-zA-ZğüşöçİĞÜŞÖÇ]\d|\d[a-zA-ZğüşöçİĞÜŞÖÇ]', text)))
    return list(features.values())

META_FEATURE_NAMES = [
    "length", "word_count", "url_present", "special_char",
    "digit_count", "upper_ratio", "avg_word_len", "char_manip"
]

meta_features = df["Message"].apply(extract_meta_features)
meta_array = np.array(meta_features.tolist(), dtype=np.float32)

# Normalizasyon
scaler = StandardScaler()
meta_array = scaler.fit_transform(meta_array)

print(f"\n✅ Meta-özellikler çıkarıldı: {meta_array.shape[1]} özellik")
print(f"   Özellikler: {META_FEATURE_NAMES}")

# ─────────────────────────────────────────
# 4. TRAIN / VALIDATION / TEST BÖLME
# ─────────────────────────────────────────

texts = df["Message"].tolist()
labels = df["label"].tolist()

X_temp, X_test, y_temp, y_test, meta_temp, meta_test = train_test_split(
    texts, labels, meta_array,
    test_size=0.15, random_state=42, stratify=labels
)

X_train, X_val, y_train, y_val, meta_train, meta_val = train_test_split(
    X_temp, y_temp, meta_temp,
    test_size=0.15, random_state=42, stratify=y_temp
)

print(f"\n✅ Veri bölümlendi:")
print(f"   Train      : {len(X_train)} örnek")
print(f"   Validation : {len(X_val)} örnek")
print(f"   Test       : {len(X_test)} örnek")

# ─────────────────────────────────────────
# 5. KAYDET
# ─────────────────────────────────────────

splits = {
    "X_train": X_train, "X_val": X_val, "X_test": X_test,
    "y_train": y_train, "y_val": y_val, "y_test": y_test,
    "meta_train": meta_train, "meta_val": meta_val, "meta_test": meta_test,
    "meta_feature_names": META_FEATURE_NAMES,
}
with open(f"{OUTPUT_DIR}/data_splits.pkl", "wb") as f:
    pickle.dump(splits, f)

with open(f"{OUTPUT_DIR}/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print(f"\n✅ Veriler '{OUTPUT_DIR}/' klasörüne kaydedildi.")
print("\n" + "=" * 60)
print("ADIM 1 TAMAMLANDI ✅")
print("Sonraki adım: python step2_bert_vectorize.py")
print("=" * 60)