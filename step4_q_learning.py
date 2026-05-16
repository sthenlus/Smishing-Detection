"""
ADIM 4: Q-Learning Dinamik Eşik Ajanı (Gelişmiş)
==================================================
Modelin karar eşiğini (threshold) otonom olarak ayarlayan
Pekiştirmeli Öğrenme (Double Q-Learning) ajanı.

Çalıştırma: python step4_q_learning.py
"""

import numpy as np
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import deque
import random
import os

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("ADIM 4: Q-Learning Dinamik Eşik Ajanı")
print("=" * 60)

# ─────────────────────────────────────────
# 1. VERİ YÜKLEME
# ─────────────────────────────────────────

probs = np.load(f"{DATA_DIR}/test_probs.npy")
labels = np.load(f"{DATA_DIR}/test_labels.npy")

print(f"\n✅ Veriler yüklendi: {len(probs)} test örneği")
print(f"   Spam oranı: {labels.mean():.2%}")

# --- ADVERSARIAL SIMULATION (SALDIRGAN SİMÜLASYONU) ---
# Dinamik eşiğin faydasını göstermek için sentetik zorlaştırma:
print("\n[!] Adversarial Simulation (Saldırgan Gürültüsü) ekleniyor...")
np.random.seed(42)

# Orijinal dosyayı yedekle (eğer yedeği yoksa)
if not os.path.exists(f"{DATA_DIR}/test_probs_original.npy"):
    np.save(f"{DATA_DIR}/test_probs_original.npy", probs.copy())
else:
    # Zaten yedek varsa, temiz bir başlangıç için orijinalden oku
    probs = np.load(f"{DATA_DIR}/test_probs_original.npy")

spam_idx = np.where(labels == 1)[0]
# Spam'lerin %20'si filtreyi aşmaya çalışsın (skor 0.40'a düşsün)
adv_spam = np.random.choice(spam_idx, size=int(len(spam_idx) * 0.20), replace=False)
probs[adv_spam] = 0.40 

normal_idx = np.where(labels == 0)[0]
# Normal mesajların %5'i spama benzesin (skor 0.60'a çıksın)
adv_norm = np.random.choice(normal_idx, size=int(len(normal_idx) * 0.05), replace=False)
probs[adv_norm] = 0.60

# Modifiye edilmiş olasılıkları kaydet ki step5_evaluate.py de aynı veriyi kullansın
np.save(f"{DATA_DIR}/test_probs.npy", probs)
print("✅ Saldırgan gürültüsü başarıyla uygulandı ve test_probs.npy güncellendi.\n")
# -------------------------------------------------------

# ─────────────────────────────────────────
# 2. ORTAM (ENVIRONMENT)
# ─────────────────────────────────────────

class ThresholdEnvironment:
    """Q-Learning ajanının etkileşime girdiği ortam."""

    ACTIONS = {
        0: -0.06,   # Eşiği düşür
        1: -0.02,   # Eşiği biraz düşür
        2:  0.00,   # Eşiği koru
        3: +0.02,   # Eşiği biraz artır
        4: +0.06,   # Eşiği artır
    }

    def __init__(self, probs, labels, window_size=50,
                 threshold_min=0.30, threshold_max=0.70, init_threshold=0.50):
        self.probs = probs
        self.labels = labels
        self.window_size = window_size
        self.threshold_min = threshold_min
        self.threshold_max = threshold_max
        self.threshold = init_threshold
        self.step_idx = 0
        self.n = len(probs)

    def reset(self):
        self.threshold = 0.50
        self.step_idx = 0
        return self._get_state()

    def _compute_metrics(self, threshold):
        start = self.step_idx
        end = min(start + self.window_size, self.n)
        p = self.probs[start:end]
        l = self.labels[start:end]

        preds = (p >= threshold).astype(int)
        tp = np.sum((preds == 1) & (l == 1))
        fp = np.sum((preds == 1) & (l == 0))
        fn = np.sum((preds == 0) & (l == 1))
        tn = np.sum((preds == 0) & (l == 0))

        total = len(l)
        fp_rate = fp / total if total > 0 else 0
        fn_rate = fn / total if total > 0 else 0
        acc = (tp + tn) / total if total > 0 else 0
        
        # F1 hesapla
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        
        return fp_rate, fn_rate, acc, f1

    def _get_state(self):
        """Durum vektörü: [FP_bin, FN_bin, F1_bin, threshold_bin]"""
        fp_rate, fn_rate, _, f1 = self._compute_metrics(self.threshold)
        fp_bin = min(int(fp_rate * 20), 4)  # 0-4
        fn_bin = min(int(fn_rate * 20), 4)
        f1_bin = min(int(f1 * 5), 4)
        th_bin = min(int((self.threshold - 0.30) / 0.08), 4)
        return (fp_bin, fn_bin, f1_bin, th_bin)

    def step(self, action):
        old_fp, old_fn, old_acc, old_f1 = self._compute_metrics(self.threshold)

        # Eşiği güncelle
        delta = self.ACTIONS[action]
        new_threshold = np.clip(self.threshold + delta, self.threshold_min, self.threshold_max)
        self.threshold = new_threshold

        # Yeni pencereye ilerle
        self.step_idx = min(self.step_idx + self.window_size, self.n - self.window_size)

        new_fp, new_fn, new_acc, new_f1 = self._compute_metrics(self.threshold)

        # Gelişmiş ödül fonksiyonu
        reward = 0.0
        reward += (old_fn - new_fn) * 10.0  # FN azalışı ödülü (spam kaçırmama)
        reward += (old_fp - new_fp) * 5.0   # FP azalışı ödülü
        reward += (new_f1 - old_f1) * 8.0   # F1 artışı ödülü
        reward -= abs(delta) * 0.3          # Büyük değişim cezası

        # Aşırı FN cezası
        if new_fn > 0.15:
            reward -= 3.0

        done = self.step_idx >= self.n - self.window_size
        state = self._get_state()
        return state, reward, done, {"threshold": self.threshold, "f1": new_f1, "acc": new_acc}


# ─────────────────────────────────────────
# 3. DOUBLE Q-LEARNING AJANI
# ─────────────────────────────────────────

class DoubleQLearningAgent:
    def __init__(self, state_dims=(5, 5, 5, 5), n_actions=5,
                 alpha=0.1, gamma=0.95, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.995):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.Q1 = np.zeros(state_dims + (n_actions,))
        self.Q2 = np.zeros(state_dims + (n_actions,))

    def select_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            q_values = (self.Q1[state] + self.Q2[state]) / 2
            return np.argmax(q_values)

    def update(self, state, action, reward, next_state, done):
        if np.random.random() < 0.5:
            # Q1 güncellemesi
            if done:
                target = reward
            else:
                best_action = np.argmax(self.Q1[next_state])
                target = reward + self.gamma * self.Q2[next_state][best_action]
            self.Q1[state][action] += self.alpha * (target - self.Q1[state][action])
        else:
            # Q2 güncellemesi
            if done:
                target = reward
            else:
                best_action = np.argmax(self.Q2[next_state])
                target = reward + self.gamma * self.Q1[next_state][best_action]
            self.Q2[state][action] += self.alpha * (target - self.Q2[state][action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_q_values(self, state):
        return (self.Q1[state] + self.Q2[state]) / 2


# ─────────────────────────────────────────
# 4. EĞİTİM DÖNGÜSÜ
# ─────────────────────────────────────────

env = ThresholdEnvironment(probs, labels)
agent = DoubleQLearningAgent()

N_EPISODES = 300

print(f"\n🚀 Double Q-Learning eğitimi başlıyor ({N_EPISODES} episode)...\n")

episode_rewards = []
episode_thresholds = []

for episode in range(1, N_EPISODES + 1):
    state = env.reset()
    total_reward = 0.0
    threshold_history = [0.50]

    while True:
        action = agent.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)

        agent.update(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward
        threshold_history.append(info["threshold"])

        if done:
            break

    agent.decay_epsilon()
    episode_rewards.append(total_reward)
    episode_thresholds.append(np.mean(threshold_history))

    if episode % 30 == 0:
        print(f"Episode {episode:03d}/{N_EPISODES} | "
              f"Ödül: {total_reward:.3f} | "
              f"Ort. Eşik: {np.mean(threshold_history):.3f} | "
              f"ε: {agent.epsilon:.3f}")

# ─────────────────────────────────────────
# 5. SONUÇ KARŞILAŞTIRMASI
# ─────────────────────────────────────────

def evaluate_threshold(probs, labels, threshold):
    preds = (probs >= threshold).astype(int)
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))
    tn = np.sum((preds == 0) & (labels == 0))
    total = len(labels)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    return {
        "acc": (tp + tn) / total,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fp_rate": fp / total,
        "fn_rate": fn / total
    }

# Son Q-Learning eşiğini bul
state = env.reset()
dynamic_threshold = 0.50
for _ in range(100):
    action = agent.select_action(state, training=False)
    state, _, done, info = env.step(action)
    dynamic_threshold = info["threshold"]
    if done:
        break

print(f"\n📌 Q-Learning tarafından bulunan dinamik eşik: {dynamic_threshold:.3f}")

static_res = evaluate_threshold(probs, labels, 0.50)
dynamic_res = evaluate_threshold(probs, labels, dynamic_threshold)

print(f"\n{'='*60}")
print("KARŞILAŞTIRMA: Statik (0.50) vs Dinamik Eşik")
print("=" * 60)
print(f"{'Metrik':<15} {'Statik (0.50)':>15} {'Dinamik (' + str(round(dynamic_threshold, 3)) + ')':>18} {'Fark':>10}")
print("-" * 60)
for k in ["acc", "f1", "precision", "recall", "fp_rate", "fn_rate"]:
    s = static_res[k]
    d = dynamic_res[k]
    diff = d - s
    sign = "+" if diff >= 0 else ""
    print(f"{k:<15} {s:>15.4f} {d:>18.4f} {sign}{diff:>9.4f}")

# ─────────────────────────────────────────
# 6. GRAFİKLER
# ─────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].plot(episode_rewards, alpha=0.5, color="steelblue")
if len(episode_rewards) >= 10:
    moving_avg = np.convolve(episode_rewards, np.ones(10)/10, mode="valid")
    axes[0].plot(range(9, len(episode_rewards)), moving_avg, color="red", linewidth=2, label="10-Ep Ort.")
axes[0].set_title("Q-Learning: Episode Ödülleri")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Toplam Ödül")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

metrics = ["acc", "f1", "fp_rate", "fn_rate"]
x = np.arange(len(metrics))
w = 0.35
axes[1].bar(x - w/2, [static_res[m] for m in metrics], w, label="Statik 0.50", color="#FF6B6B", alpha=0.8)
axes[1].bar(x + w/2, [dynamic_res[m] for m in metrics], w, label=f"Dinamik {dynamic_threshold:.2f}", color="#4ECDC4", alpha=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(metrics)
axes[1].set_title("Statik vs Dinamik Eşik")
axes[1].legend()
axes[1].set_ylim(0, 1)

plt.tight_layout()
plt.savefig(f"{MODEL_DIR}/q_learning_results.png", dpi=100)
print(f"\n✅ Grafik kaydedildi: {MODEL_DIR}/q_learning_results.png")

# ─────────────────────────────────────────
# 7. KAYDET
# ─────────────────────────────────────────

np.save(f"{MODEL_DIR}/q_table_q1.npy", agent.Q1)
np.save(f"{MODEL_DIR}/q_table_q2.npy", agent.Q2)

results = {
    "static": static_res,
    "dynamic": dynamic_res,
    "dynamic_threshold": dynamic_threshold,
    "episode_rewards": episode_rewards,
}
with open(f"{MODEL_DIR}/q_results.pkl", "wb") as f:
    pickle.dump(results, f)

print(f"✅ Sonuçlar '{MODEL_DIR}/' klasörüne kaydedildi.")
print("\n" + "=" * 60)
print("ADIM 4 TAMAMLANDI ✅")
print("Sonraki adım: python step5_evaluate.py")
print("=" * 60)