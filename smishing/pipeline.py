"""Deneyler: çapraz doğrulama, metin saldırısı testi, karşılaştırma ve son modelin eğitimi."""
import json

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from . import attacks, config as cfg
from .data import split, training_similarity
from .encoder import DEVICE, Encoder, TokenStore
from .model import predict, train_model
from .text import meta_features, normalize

SCORES = cfg.RESULT_DIR / "scores.npz"
MODELS = ("tfidf", "duz", "dayanikli")  # temel model | saldırı görmemiş ağ | saldırı örnekleriyle eğitilmiş ağ (asıl model)


def _training_data(df, fillers):
    """Temiz mesajlar + her mesajın bozulmuş kopyaları. i. mesajın c. kopyası i + c * len(df) satırındadır."""
    rng, texts = np.random.default_rng(cfg.SEED), df["text"].tolist()
    for c in range(cfg.N_COPIES):
        kinds = rng.choice(attacks.TRAIN_ATTACKS, len(df))
        texts += [normalize(attacks.attack(t, k, f"egitim-{c}", fillers["egitim"])) for t, k in zip(df["text"], kinds)]
    meta = np.stack([meta_features(t) for t in texts])
    return texts, meta, np.tile(df["label"].to_numpy(), cfg.N_COPIES + 1)


def _with_copies(rows, n):
    return np.concatenate([rows + n * c for c in range(cfg.N_COPIES + 1)])


def _tfidf_model():
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return make_pipeline(make_union(words, chars), LogisticRegression(alpha=0.1, max_iter=3000))


def cross_validate(df, fillers):
    """Her mesaj bir kez test edilir. Skorlar results/scores.npz dosyasına yazılır (sütun 0: temiz, sonrası: saldırılar)."""
    n = len(df)
    texts, meta, labels = _training_data(df, fillers)
    store = TokenStore(texts)
    shape = (n, 1 + len(attacks.ALL_ATTACKS))
    test = {m: np.full(shape, np.nan, np.float32) for m in MODELS}
    val = {m: np.full(shape, np.nan, np.float32) for m in MODELS}
    fitted = {}
    for k in range(cfg.N_FOLDS):
        tr, va, te = split(df, k)
        print(f"Tur {k + 1}/{cfg.N_FOLDS}: eğitim {len(tr)}, doğrulama {len(va)}, test {len(te)} mesaj")
        fitted["duz", k] = train_model(store, meta, labels, tr, seed=cfg.SEED + k)
        rows = _with_copies(tr, n)
        fitted["dayanikli", k] = train_model(store, meta, labels, rows, seed=cfg.SEED + k)
        fitted["tfidf", k] = tfidf = _tfidf_model().fit([texts[i] for i in rows], labels[rows])
        for target, part in ((test, te), (val, va)):
            target["tfidf"][part, 0] = tfidf.predict_proba([texts[i] for i in part])[:, 1]
            for name in ("duz", "dayanikli"):
                target[name][part, 0] = predict(fitted[name, k], store, meta, part)
    del store
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    _score_attacks(df, fillers, fitted, test, val)
    cfg.RESULT_DIR.mkdir(exist_ok=True)
    np.savez_compressed(SCORES, label=df["label"], kind=df["kind"].to_numpy(str), fold=df["fold"], group=df["group"],
                        category=df["category"].to_numpy(str), similarity=training_similarity(df), attacks=np.array(("temiz",) + attacks.ALL_ATTACKS),
                        **{f"test_{m}": test[m] for m in MODELS}, **{f"val_{m}": val[m] for m in MODELS})


def _score_attacks(df, fillers, fitted, test, val):
    """Mesaj metnini bozar, BERTurk'ten yeniden geçirir ve puanlar.

    Tehdit mesajlarına bütün saldırılar uygulanır. Normal mesajlara rastgele bir tanesi uygulanır: amaç,
    modelin yalnızca "yazısı bozuk" diye normal bir mesajı işaretleyip işaretlemediğini görmektir.
    """
    encoder, text = Encoder(), df["text"].to_numpy()
    threat, fold = df["label"].to_numpy() == 1, df["fold"].to_numpy()
    only = np.random.default_rng(cfg.SEED).choice(attacks.ALL_ATTACKS, len(df))
    for column, kind in enumerate(attacks.ALL_ATTACKS, 1):
        for f in range(cfg.N_FOLDS):
            rows = np.flatnonzero((fold == f) & (threat | (only == kind)))
            changed = [normalize(attacks.attack(t, kind, "test", fillers["test"])) for t in text[rows]]
            previous = (f - 1) % cfg.N_FOLDS  # f. kat, bir önceki turun doğrulama verisiydi
            test["tfidf"][rows, column] = fitted["tfidf", f].predict_proba(changed)[:, 1]
            val["tfidf"][rows, column] = fitted["tfidf", previous].predict_proba(changed)[:, 1]
            meta = torch.from_numpy(np.stack([meta_features(t) for t in changed])).to(DEVICE)
            with torch.inference_mode():
                for part, vectors, mask in encoder.batches(changed):
                    for name in ("duz", "dayanikli"):
                        m = meta[torch.as_tensor(part.copy())]
                        test[name][rows[part], column] = torch.sigmoid(fitted[name, f](vectors, mask, m)).cpu().numpy()
                        val[name][rows[part], column] = torch.sigmoid(fitted[name, previous](vectors, mask, m)).cpu().numpy()
        print(f"  saldırı puanlandı: {kind}")


class _FirstTokenOnly:
    """Karşılaştırma için: her mesajı yalnız [CLS] vektörüyle temsil eder (projenin ilk sürümündeki yaklaşım)."""

    def __init__(self, store):
        self.store = store

    def batch(self, rows):
        vectors, mask = self.store.batch(rows)
        return vectors[:, :1], mask[:, :1]


def compare(df, fillers) -> dict:
    """Modelin parçaları tek tek çıkarılınca ne oluyor? (saldırı eğitimi olmadan)"""
    texts, meta, labels = _training_data(df, fillers)
    store = TokenStore(texts)
    variants = {"yalnız sayısal özellikler": (store, {"use_text": False}), "yalnız metin": (store, {"use_meta": False}),
                "[CLS] vektörü + sayısal": (_FirstTokenOnly(store), {})}
    out = {}
    for name, (source, options) in variants.items():
        scores = np.full(len(df), np.nan, np.float32)
        for k in range(cfg.N_FOLDS):
            tr, _, te = split(df, k)
            scores[te] = predict(train_model(source, meta, labels, tr, seed=cfg.SEED + k, **options), source, meta, te)
        out[name] = scores
        print(f"  karşılaştırma bitti: {name}")
    np.savez_compressed(cfg.RESULT_DIR / "comparison.npz", **out)
    return out


def train_final(df, fillers):
    """Demodaki model: çapraz doğrulamayla ölçülen ayarların aynısı, bu kez bütün veriyle eğitilir."""
    texts, meta, labels = _training_data(df, fillers)
    net = train_model(TokenStore(texts), meta, labels, np.arange(len(labels)), verbose=True)
    cfg.MODEL_DIR.mkdir(exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, cfg.MODEL_DIR / "smishing_net.pt")
    save_settings(bert_model=cfg.BERT_MODEL, max_tokens=cfg.MAX_TOKENS, training_messages=len(df))


def save_settings(**values):
    path = cfg.MODEL_DIR / "model.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**settings, **values}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
