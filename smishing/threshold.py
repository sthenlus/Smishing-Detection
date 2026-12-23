"""Karar eşiği: sabit eşik seçimi ve eşiği akış içinde ayarlayan Double Q-Learning ajanı.

Mesajlar 50'lik pencereler hâlinde gelir. Bazı dönemlerde saldırı dalgası olur: tehdit mesajlarının
bir kısmı bozulmuş metinle gelir. Ajan bir pencerenin geri bildirimine (kaçan tehdit ve yanlış alarm
sayısı) bakıp SONRAKİ pencerenin eşiğini ayarlar; yani o pencerenin etiketlerini görmeden karar verir.
"""
import numpy as np

from . import config as cfg

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)  # seçilebilecek eşikler
ACTIONS = (-3, -1, 0, 1, 3)                      # ızgarada kaç adım kayılacağı


def best_fixed_threshold(streams) -> float:
    """Verilen (doğrulama) akışlarında toplam maliyeti en düşük yapan sabit eşik."""
    errors = np.sum([s.errors.sum(0) for s in streams], axis=0)
    return float(GRID[np.argmin(cfg.FN_COST * errors[:, 0] + cfg.FP_COST * errors[:, 1])])


def oracle_thresholds(streams) -> list:
    """Üst sınır: saldırı dalgasını önceden bilen ve iki durumun en iyi eşiğini bu akışların etiketlerinden seçen "kâhin"."""
    best = {}
    for wave in (False, True):
        errors = np.sum([s.errors[np.array(s.wave) == wave].sum(0) for s in streams], axis=0)
        best[wave] = GRID[np.argmin(cfg.FN_COST * errors[:, 0] + cfg.FP_COST * errors[:, 1])]
    return [np.where(s.wave, best[True], best[False]) for s in streams]


class MessageStream:
    """Etiketli mesajlardan, içinde saldırı dalgaları olan rastgele bir akış üretir."""

    def __init__(self, clean, attacked, labels, seed, windows=60, window=50, attack_share=0.6, switch=0.1):
        """clean: (n,) temiz skorlar; attacked: (n, saldırı) bozulmuş metnin skorları (normal mesajda kullanılmaz)."""
        rng = np.random.default_rng(seed)
        threats, normals = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        self.scores, self.labels, self.wave = [], [], []
        wave = rng.random() < 0.5
        for _ in range(windows):
            wave = wave ^ (rng.random() < switch)
            n_threat = rng.binomial(window, cfg.THREAT_SHARE)
            t, n = rng.choice(threats, n_threat), rng.choice(normals, window - n_threat)
            s = clean[t].copy()
            if wave:
                hit = rng.random(n_threat) < attack_share
                s[hit] = attacked[t[hit], rng.integers(attacked.shape[1], size=hit.sum())]
            self.scores.append(np.r_[s, clean[n]])
            self.labels.append(np.r_[np.ones(n_threat, int), np.zeros(window - n_threat, int)])
            self.wave.append(wave)
        # errors[i, g] = (kaçan tehdit, yanlış alarm): i. pencerede g. eşik kullanılsaydı
        flagged = np.stack(self.scores)[:, None, :] >= GRID[None, :, None]
        threat = np.stack(self.labels)[:, None, :] == 1
        self.errors = np.stack([(~flagged & threat).sum(2), (flagged & ~threat).sum(2)], axis=2)

    def __len__(self):
        return len(self.scores)


class DoubleQAgent:
    """Durum: son penceredeki (kaçan tehdit, yanlış alarm) düzeyi ve şu anki eşik.

    İki Q tablosu tutulur: biri en iyi eylemi seçer, diğeri değerini söyler. Böylece tek tablolu
    Q-Learning'in değerleri olduğundan yüksek tahmin etme eğilimi azalır.
    """

    LEVELS = np.array([0, 1, 2, 4, 7])  # 0, 1, 2-3, 4-6, 7+

    def __init__(self, seed=cfg.SEED, gamma=0.8):
        self.q = np.zeros((2, len(self.LEVELS), len(self.LEVELS), len(GRID), len(ACTIONS)))
        self.visits = np.zeros_like(self.q)
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def state(self, errors, position):
        fn, fp = np.searchsorted(self.LEVELS, errors, "right") - 1
        return int(fn), int(fp), position

    def act(self, state, epsilon=0.0):
        if epsilon and self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        values = self.q[:, *state].sum(0)
        best = np.flatnonzero(values >= values.max() - 1e-12)
        return int(best[np.argmin(np.abs(np.array(ACTIONS)[best]))])  # eşitlikte eşiği en az oynatan

    def learn(self, state, action, reward, nxt):
        i = int(self.rng.integers(2))
        target = reward + self.gamma * self.q[1 - i][nxt][int(np.argmax(self.q[i][nxt]))]
        cell = (i, *state, action)
        self.visits[cell] += 1
        self.q[cell] += (target - self.q[cell]) / self.visits[cell] ** 0.7  # çok denenen hücre daha az oynar

    def run(self, stream, start, epsilon=0.0, learn=False):
        """Akışı baştan sona işler; her pencerede kullanılan eşikleri döndürür."""
        position = int(np.argmin(np.abs(GRID - start)))
        used = [position]
        state = self.state(stream.errors[0, position], position)
        for i in range(1, len(stream)):
            action = self.act(state, epsilon)
            position = min(max(position + ACTIONS[action], 0), len(GRID) - 1)
            fn, fp = stream.errors[i, position]
            nxt = self.state((fn, fp), position)
            if learn:
                self.learn(state, action, -(cfg.FN_COST * fn + cfg.FP_COST * fp), nxt)
            used.append(position)
            state = nxt
        return GRID[used]

    def fit(self, make_stream, start, episodes=3000):
        """make_stream(seed) -> MessageStream. Keşif oranı 1'den 0.05'e iner."""
        for e in range(episodes):
            self.run(make_stream(e), start, epsilon=max(0.05, 1 - 1.3 * e / episodes), learn=True)
        return self


def stream_metrics(stream, thresholds) -> dict:
    """Bir akışta verilen eşiklerle elde edilen metrikler."""
    s, y = np.concatenate(stream.scores), np.concatenate(stream.labels)
    flagged = s >= np.repeat(np.broadcast_to(thresholds, len(stream)), [len(w) for w in stream.scores])
    tp, fn = np.sum(flagged & (y == 1)), np.sum(~flagged & (y == 1))
    fp, tn = np.sum(flagged & (y == 0)), np.sum(~flagged & (y == 0))
    return {"cost": (cfg.FN_COST * fn + cfg.FP_COST * fp) / len(y), "accuracy": (tp + tn) / len(y),
            "f1": 2 * tp / (2 * tp + fp + fn), "recall": tp / (tp + fn), "false_alarm": fp / (fp + tn)}
