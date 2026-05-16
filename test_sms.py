import numpy as np
import pickle
import torch
import torch.nn as nn
import re, os
from transformers import BertTokenizer, BertModel

DEVICE = torch.device("cpu")
MODEL_DIR = "models"
DATA_DIR = "data"
BERT_MODEL = "dbmdz/bert-base-turkish-cased"

class CNNBiLSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(768, 64, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveMaxPool1d(output_size=4)
        self.bilstm = nn.LSTM(64, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.meta_fc = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.5))
        self.fusion_fc = nn.Sequential(
            nn.Linear(160, 64), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.dropout = nn.Dropout(0.5)

    def forward(self, emb, meta):
        x = self.bn1(torch.relu(self.conv1(emb)))
        x = self.pool(x).permute(0, 2, 1)
        lstm_out, _ = self.bilstm(x)
        x = self.dropout(lstm_out[:, -1, :])
        m = self.meta_fc(meta)
        return self.fusion_fc(torch.cat([x, m], dim=1)).squeeze(1)

def load_model():
    print("Model yukleniyor...", end=" ", flush=True)
    with open(f"{DATA_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    model = CNNBiLSTMClassifier().to(DEVICE)
    model.load_state_dict(torch.load(f"{MODEL_DIR}/best_cnn_bilstm.pt", map_location=DEVICE))
    model.eval()
    with open(f"{MODEL_DIR}/q_results.pkl", "rb") as f:
        dynamic_threshold = pickle.load(f)["dynamic_threshold"]
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)
    bert_model = BertModel.from_pretrained(BERT_MODEL).to(DEVICE).eval()
    print("Hazir!")
    print(f"   Dinamik esik: {dynamic_threshold:.3f}")
    return model, scaler, tokenizer, bert_model, dynamic_threshold

def extract_meta(text):
    return np.array([
        len(text), len(text.split()),
        int(bool(re.search(r'http[s]?://|www\.', text, re.I))),
        len(re.findall(r'[!@#$%^&*()_+=\[\]{};:\'\"\\|,.<>/?]', text)),
        len(re.findall(r'\d', text)),
        sum(1 for c in text if c.isupper()) / max(len(text), 1),
        np.mean([len(w) for w in text.split()]) if text.split() else 0,
        int(bool(re.search(r'[a-zA-ZğüşöçİĞÜŞÖÇ]\d|\d[a-zA-ZğüşöçİĞÜŞÖÇ]', text)))
    ], dtype=np.float32)

def get_bert_embedding(text, tokenizer, bert_model):
    enc = tokenizer(text, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = bert_model(input_ids=enc["input_ids"].to(DEVICE),
                        attention_mask=enc["attention_mask"].to(DEVICE),
                        token_type_ids=enc["token_type_ids"].to(DEVICE))
    return out.last_hidden_state[:, 0, :].cpu().numpy()

def predict_sms(text, model, scaler, tokenizer, bert_model, dynamic_threshold):
    emb = torch.tensor(get_bert_embedding(text, tokenizer, bert_model)).unsqueeze(-1).to(DEVICE)
    meta = scaler.transform(extract_meta(text).reshape(1, -1)).astype(np.float32)
    with torch.no_grad():
        prob = model(emb, torch.tensor(meta).to(DEVICE)).item()
    static_pred = "SPAM" if prob >= 0.50 else "NORMAL"
    dynamic_pred = "SPAM" if prob >= dynamic_threshold else "NORMAL"
    return prob, static_pred, dynamic_pred

def print_result(text, prob, static_pred, dynamic_pred, dynamic_threshold):
    bar = "█" * int(prob * 30) + "░" * (30 - int(prob * 30))
    s_icon = "🔴 SPAM" if static_pred == "SPAM" else "🟢 NORMAL"
    d_icon = "🔴 SPAM" if dynamic_pred == "SPAM" else "🟢 NORMAL"
    print("\n" + "─" * 60)
    print(f"  Mesaj: {text[:80]}{'...' if len(text)>80 else ''}")
    print(f"  Risk:   [{bar}] {prob:.4f} (%{prob*100:.1f})")
    print(f"  Statik  (0.50)              → {s_icon}")
    print(f"  Dinamik ({dynamic_threshold:.3f})              → {d_icon}")
    if prob >= 0.80:    print("  ⚠️  YUKSEK RISK!")
    elif prob >= 0.50:  print("  ⚡ ORTA RISK!")
    elif prob >= 0.30:  print("  ℹ️  DUSUK RISK!")
    else:               print("  ✅ GUVENLI!")
    print("─" * 60)

TEST_MESAJLARI = {
    "Spam Ornekleri": [
        "Hesabiniz bloke edildi! Hemen tiklayin: http://banka-giris.tk/dogrula",
        "TEBRIKLER! 5000 TL kazandiniz. www.kazan.ml",
        "Kargonuz yolda! Takip: http://kargo-takip.xyz/12345",
        "Sifreniz ele gecirildi! http://guvenlik.tk",
        "SON FIRSAT! %90 indirim! Tiklayin: bit.ly/indirim",
        "Bankanizdan kredi onaylandi! www.kredi-onay.ml",
    ],
    "Normal Mesaj Ornekleri": [
        "Aksam toplantiya gelecek misin?",
        "Anneni ara, seni ariyor.",
        "Yarin sinav var, iyi calismalar!",
        "Marketten ekmek alir misin?",
        "Bugun hava cok guzel, piknik yapalim mi?",
        "Dogum gunun kutlu olsun!",
    ],
    "Supheli Mesajlar": [
        "Size ozel kampanya! 100 TL hediye ceki. www.hediye.com",
        "Faturaniz odendi. Kontrol: fatura-kontrol.com",
    ]
}

def main():
    print("\n" + "=" * 60)
    print("   📱 SMS SMISHING TESPIT SISTEMI")
    print("   CNN-BiLSTM + Q-Learning Dinamik Esik")
    print("=" * 60)

    try:
        model, scaler, tokenizer, bert_model, dyn_th = load_model()
    except Exception as e:
        print(f"\nHATA: {e}")
        return

    while True:
        print("\n" + "=" * 60)
        print("SECENEKLER:")
        print("  1) SMS girerek test et")
        print("  2) Hazir spam mesajlarini test et")
        print("  3) Hazir normal mesajlari test et")
        print("  4) Supheli mesajlari test et")
        print("  5) Tum hazir mesajlari test et")
        print("  6) Hizli karsilastirma tablosu")
        print("  0) Cikis")

        secim = input("\nSeciminiz: ").strip()

        if secim == "0":
            print("Cikiliyor...")
            break
        elif secim == "1":
            text = input("SMS metnini girin: ").strip()
            if text:
                prob, sp, dp = predict_sms(text, model, scaler, tokenizer, bert_model, dyn_th)
                print_result(text, prob, sp, dp, dyn_th)
        elif secim in ["2", "3", "4"]:
            kategoriler = {"2": "Spam Ornekleri", "3": "Normal Mesaj Ornekleri", "4": "Supheli Mesajlar"}
            for msg in TEST_MESAJLARI[kategoriler[secim]]:
                prob, sp, dp = predict_sms(msg, model, scaler, tokenizer, bert_model, dyn_th)
                print_result(msg, prob, sp, dp, dyn_th)
        elif secim == "5":
            for kat, mesajlar in TEST_MESAJLARI.items():
                print(f"\n{'─'*60}\n  {kat}\n{'─'*60}")
                for msg in mesajlar:
                    prob, sp, dp = predict_sms(msg, model, scaler, tokenizer, bert_model, dyn_th)
                    print_result(msg, prob, sp, dp, dyn_th)
        elif secim == "6":
            tum_mesajlar = []
            for v in TEST_MESAJLARI.values():
                tum_mesajlar.extend(v)
            print(f"\n{'Mesaj':<45} {'Risk':>7} {'Statik':>8} {'Dinamik':>8}")
            print("-" * 70)
            for msg in tum_mesajlar:
                prob, sp, dp = predict_sms(msg, model, scaler, tokenizer, bert_model, dyn_th)
                kisa = msg[:42] + "..." if len(msg) > 42 else msg
                s = "🔴" if sp == "SPAM" else "🟢"
                d = "🔴" if dp == "SPAM" else "🟢"
                print(f"{kisa:<45} {prob:>6.3f} {s:>8} {d:>8}")
        else:
            print("Gecersiz secim!")

if __name__ == "__main__":
    main()
