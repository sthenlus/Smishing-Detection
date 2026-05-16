"""
ADIM 5: Final Değerlendirme ve Görselleştirme
===============================================
Tüm sonuçları birleştirir, karmaşıklık matrisi ve
kapsamlı karşılaştırma grafikleri üretir.

Çalıştırma: python step5_evaluate.py
"""

import numpy as np
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import os

DATA_DIR = "data"
MODEL_DIR = "models"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("ADIM 5: Final Değerlendirme")
print("=" * 60)

# ─────────────────────────────────────────
# 1. VERİ YÜKLEME
# ─────────────────────────────────────────

probs = np.load(f"{DATA_DIR}/test_probs.npy")
labels = np.load(f"{DATA_DIR}/test_labels.npy")

with open(f"{MODEL_DIR}/q_results.pkl", "rb") as f:
    q_results = pickle.load(f)

dynamic_threshold = q_results["dynamic_threshold"]

print(f"\n✅ Veriler yüklendi.")
print(f"   Test seti: {len(probs)} örnek")
print(f"   Dinamik eşik: {dynamic_threshold:.3f}")

# ─────────────────────────────────────────
# 2. TAHMİNLER
# ─────────────────────────────────────────

static_preds = (probs >= 0.50).astype(int)
dynamic_preds = (probs >= dynamic_threshold).astype(int)

print("\n" + "=" * 60)
print("STATİK EŞİK (0.50) - Sınıflandırma Raporu")
print("=" * 60)
print(classification_report(labels, static_preds, target_names=["Normal", "Spam"]))

print("=" * 60)
print(f"DİNAMİK EŞİK ({dynamic_threshold:.2f}) - Sınıflandırma Raporu")
print("=" * 60)
print(classification_report(labels, dynamic_preds, target_names=["Normal", "Spam"]))

# ─────────────────────────────────────────
# 3. GRAFİKLER
# ─────────────────────────────────────────

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Smishing Tespit Sistemi - Final Sonuçlar", fontsize=14, fontweight="bold")

# Karmaşıklık Matrisi (Statik)
ax1 = fig.add_subplot(2, 3, 1)
cm_s = confusion_matrix(labels, static_preds)
sns.heatmap(cm_s, annot=True, fmt="d", cmap="Reds", ax=ax1,
            xticklabels=["Normal", "Spam"], yticklabels=["Normal", "Spam"])
ax1.set_title("Karmaşıklık Matrisi\n(Statik Eşik: 0.50)")
ax1.set_ylabel("Gerçek")
ax1.set_xlabel("Tahmin")

# Karmaşıklık Matrisi (Dinamik)
ax2 = fig.add_subplot(2, 3, 2)
cm_d = confusion_matrix(labels, dynamic_preds)
sns.heatmap(cm_d, annot=True, fmt="d", cmap="Blues", ax=ax2,
            xticklabels=["Normal", "Spam"], yticklabels=["Normal", "Spam"])
ax2.set_title(f"Karmaşıklık Matrisi\n(Dinamik Eşik: {dynamic_threshold:.2f})")
ax2.set_ylabel("Gerçek")
ax2.set_xlabel("Tahmin")

# ROC Eğrisi
ax3 = fig.add_subplot(2, 3, 3)
fpr, tpr, thresholds = roc_curve(labels, probs)
roc_auc = auc(fpr, tpr)
ax3.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
ax3.plot([0, 1], [0, 1], "k--", lw=1)
idx_s = np.argmin(np.abs(thresholds - 0.50))
ax3.scatter(fpr[idx_s], tpr[idx_s], color="red", s=80, zorder=5, label="Statik 0.50")
idx_d = np.argmin(np.abs(thresholds - dynamic_threshold))
ax3.scatter(fpr[idx_d], tpr[idx_d], color="blue", s=80, zorder=5, label=f"Dinamik {dynamic_threshold:.2f}")
ax3.set_xlabel("False Positive Rate")
ax3.set_ylabel("True Positive Rate")
ax3.set_title("ROC Eğrisi")
ax3.legend()

# Metrik Karşılaştırması
ax4 = fig.add_subplot(2, 3, 4)
s = q_results["static"]
d = q_results["dynamic"]
metrics = ["Accuracy", "F1", "Precision", "Recall"]
static_vals = [s["acc"], s["f1"], s["precision"], s["recall"]]
dynamic_vals = [d["acc"], d["f1"], d["precision"], d["recall"]]

x = np.arange(len(metrics))
w = 0.35
bars_s = ax4.bar(x - w/2, static_vals, w, label="Statik (0.50)", color="#FF6B6B", alpha=0.85)
bars_d = ax4.bar(x + w/2, dynamic_vals, w, label=f"Dinamik ({dynamic_threshold:.2f})", color="#4ECDC4", alpha=0.85)

for bar in bars_s:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{bar.get_height():.3f}", ha="center", fontsize=8)
for bar in bars_d:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{bar.get_height():.3f}", ha="center", fontsize=8)

ax4.set_xticks(x)
ax4.set_xticklabels(metrics)
ax4.set_ylim(0, 1.15)
ax4.set_title("Metrik Karşılaştırması")
ax4.legend()

# FP / FN Oranları
ax5 = fig.add_subplot(2, 3, 5)
error_metrics = ["FP Rate", "FN Rate"]
static_errs = [s["fp_rate"], s["fn_rate"]]
dynamic_errs = [d["fp_rate"], d["fn_rate"]]

x = np.arange(len(error_metrics))
ax5.bar(x - w/2, static_errs, w, label="Statik", color="#FF6B6B", alpha=0.85)
ax5.bar(x + w/2, dynamic_errs, w, label="Dinamik", color="#4ECDC4", alpha=0.85)
ax5.set_xticks(x)
ax5.set_xticklabels(error_metrics)
ax5.set_title("Hata Oranları (Düşük = İyi)")
ax5.legend()
for i, (sv, dv) in enumerate(zip(static_errs, dynamic_errs)):
    ax5.text(i - w/2, sv + 0.002, f"{sv:.3f}", ha="center", fontsize=9)
    ax5.text(i + w/2, dv + 0.002, f"{dv:.3f}", ha="center", fontsize=9)

# Q-Learning Eğitim Süreci
ax6 = fig.add_subplot(2, 3, 6)
rewards = q_results["episode_rewards"]
ax6.plot(rewards, alpha=0.4, color="steelblue", label="Ham ödül")
window = 10
if len(rewards) >= window:
    moving_avg = np.convolve(rewards, np.ones(window)/window, mode="valid")
    ax6.plot(range(window-1, len(rewards)), moving_avg, color="red", linewidth=2, label=f"{window}-ep Ort.")
ax6.set_title("Q-Learning Eğitim Süreci")
ax6.set_xlabel("Episode")
ax6.set_ylabel("Toplam Ödül")
ax6.legend()

plt.tight_layout()
out_path = f"{OUT_DIR}/final_results.png"
plt.savefig(out_path, dpi=120, bbox_inches="tight")
print(f"\n✅ Final grafik kaydedildi: {out_path}")

# ─────────────────────────────────────────
# 4. ÖZET RAPOR
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("📊 PROJE ÖZET RAPORU")
print("=" * 60)

print(f"""
Model         : CNN-BiLSTM + Double Q-Learning Dinamik Eşik
Veri Seti     : Turkish SMS Collection ({len(probs)} test örneği)

┌─────────────┬────────────────┬──────────────────┬──────────┐
│ Metrik      │ Statik (0.50)  │ Dinamik ({dynamic_threshold:.2f})  │   Fark   │
├─────────────┼────────────────┼──────────────────┼──────────┤
│ Accuracy    │   {s['acc']:.4f}       │   {d['acc']:.4f}          │  {d['acc']-s['acc']:+.4f}  │
│ F1-Score    │   {s['f1']:.4f}       │   {d['f1']:.4f}          │  {d['f1']-s['f1']:+.4f}  │
│ Precision   │   {s['precision']:.4f}       │   {d['precision']:.4f}          │  {d['precision']-s['precision']:+.4f}  │
│ Recall      │   {s['recall']:.4f}       │   {d['recall']:.4f}          │  {d['recall']-s['recall']:+.4f}  │
│ FP Rate ↓   │   {s['fp_rate']:.4f}       │   {d['fp_rate']:.4f}          │  {d['fp_rate']-s['fp_rate']:+.4f}  │
│ FN Rate ↓   │   {s['fn_rate']:.4f}       │   {d['fn_rate']:.4f}          │  {d['fn_rate']-s['fn_rate']:+.4f}  │
└─────────────┴────────────────┴──────────────────┴──────────┘

✅ Hipotez Doğrulama:
   Q-Learning dinamik eşiği, FP ve FN oranlarını optimize ederek
   genel sistem başarısını {"artırdı ✅" if d['f1'] >= s['f1'] else "test edildi"}
""")

print("=" * 60)
print("TÜM ADIMLAR TAMAMLANDI ✅")
print("Sonuçlar 'results/' klasöründe bulunabilir.")
print("=" * 60)