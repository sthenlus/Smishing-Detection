"""
ADIM 2: BERT ile Vektörleştirme (BERTurk)
==========================================
SMS metinlerini Türkçe BERT modeli ile vektörel matrislere dönüştürür.
Model: dbmdz/bert-base-turkish-cased

Çalıştırma: python step2_bert_vectorize.py
NOT: İlk çalıştırmada ~500MB model indirilir (internet gerekli).
"""

import pickle
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BERT_MODEL = "dbmdz/bert-base-turkish-cased"
BATCH_SIZE = 32
MAX_LEN = 128
DATA_DIR = "data"

print("=" * 60)
print("ADIM 2: BERT Vektörleştirme")
print("=" * 60)
print(f"\n🖥️  Kullanılan cihaz: {DEVICE}")

# ─────────────────────────────────────────
# 1. VERİLERİ YÜKLE
# ─────────────────────────────────────────

with open(f"{DATA_DIR}/data_splits.pkl", "rb") as f:
    splits = pickle.load(f)

X_train = splits["X_train"]
X_val = splits["X_val"]
X_test = splits["X_test"]

print(f"\n✅ Veriler yüklendi.")
print(f"   Train: {len(X_train)} metin")
print(f"   Val:   {len(X_val)} metin")
print(f"   Test:  {len(X_test)} metin")

# ─────────────────────────────────────────
# 2. BERT TOKENIZER & MODEL
# ─────────────────────────────────────────

print(f"\n⬇️  BERT modeli yükleniyor: {BERT_MODEL}")
print("   (İlk çalıştırmada ~500MB indirilir, lütfen bekleyin...)")
tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)
bert_model = BertModel.from_pretrained(BERT_MODEL)
bert_model.to(DEVICE)
bert_model.eval()
print("✅ Model yüklendi.")

# ─────────────────────────────────────────
# 3. EMBEDDING FONKSIYONU
# ─────────────────────────────────────────

def get_bert_embeddings(texts, batch_size=BATCH_SIZE):
    """BERT [CLS] token embedding'lerini döndürür."""
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="BERT encoding"):
        batch = texts[i:i + batch_size]

        encoded = tokenizer(
            batch,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)
        token_type_ids = encoded["token_type_ids"].to(DEVICE)

        with torch.no_grad():
            outputs = bert_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        all_embeddings.append(cls_embeddings)

    return np.vstack(all_embeddings)

# ─────────────────────────────────────────
# 4. EMBEDDİNG'LERİ HESAPLA
# ─────────────────────────────────────────

print("\n🔄 Train embedding hesaplanıyor...")
train_embeddings = get_bert_embeddings(X_train)

print("\n🔄 Validation embedding hesaplanıyor...")
val_embeddings = get_bert_embeddings(X_val)

print("\n🔄 Test embedding hesaplanıyor...")
test_embeddings = get_bert_embeddings(X_test)

print(f"\n✅ Embedding boyutları:")
print(f"   Train : {train_embeddings.shape}")
print(f"   Val   : {val_embeddings.shape}")
print(f"   Test  : {test_embeddings.shape}")

# ─────────────────────────────────────────
# 5. KAYDET
# ─────────────────────────────────────────

np.save(f"{DATA_DIR}/train_embeddings.npy", train_embeddings)
np.save(f"{DATA_DIR}/val_embeddings.npy", val_embeddings)
np.save(f"{DATA_DIR}/test_embeddings.npy", test_embeddings)

print(f"\n✅ Embedding'ler '{DATA_DIR}/' klasörüne kaydedildi.")
print("\n" + "=" * 60)
print("ADIM 2 TAMAMLANDI ✅")
print("Sonraki adım: python step3_train_cnn_bilstm.py")
print("=" * 60)