"""Veri: iki kaynağı birleştirir, kopyaları atar, benzer mesajları bölmeden aynı kata koyar.

1. TurkishSMSCollection (Karasoy & Ballı, 2021): sohbet mesajları (normal) + reklam mesajları (spam)
2. smishing-tr (esadozkan, CC BY-NC 4.0): gerçek oltalama SMS'leri + gerçek kurum bildirimleri
"""
import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from . import config as cfg
from .text import clean_scraping_marks, normalize

STR_DIR = cfg.DATA_DIR / "smishing_tr"
_ASCII = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def download_smishing_tr() -> None:
    """smishing-tr dosyalarını sabit bir sürümden indirir ve SHA-256 ile doğrular."""
    STR_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg.STR_SHA256.items():
        path = STR_DIR / name
        if not path.exists():
            print(f"İndiriliyor: {name}")
            with urllib.request.urlopen(f"{cfg.STR_URL}/{name}", timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise RuntimeError(f"{name} beklenen dosya değil (SHA-256 uyuşmuyor)")
            path.write_bytes(content)


def _load_tsc() -> pd.DataFrame:
    df = pd.read_csv(cfg.TSC_PATH, sep=";").dropna(subset=["Message", "GroupText"])
    spam = df["GroupText"].str.strip() == "Spam"
    out = pd.DataFrame({"text": df["Message"].map(normalize), "label": spam.astype(int)})
    out["kind"] = np.where(spam, "reklam", "sohbet")
    out["source"], out["category"] = "TurkishSMSCollection", ""
    # Group'u boş olan satırlar koleksiyona sonradan elle eklenmiş mesajlar: yalnız eğitimde kullanılır.
    out["train_only"] = df["Group"].isna()
    return out


def _load_smishing_tr() -> pd.DataFrame:
    download_smishing_tr()
    rows = [json.loads(line) for name in cfg.STR_SHA256 for line in (STR_DIR / name).read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)
    smishing = df["label"] == "smishing"
    out = pd.DataFrame({"text": df["text"].map(clean_scraping_marks).map(normalize), "label": smishing.astype(int)})
    out["kind"] = np.where(smishing, "smishing", "bildirim")
    out["source"], out["category"] = "smishing-tr", df["category"]  # hukuk, kargo, banka...
    out["train_only"] = df["source"] == "sentetik"  # şablonla üretilenler teste girmez
    return out


def template(text: str) -> str:
    """Rakam, noktalama, maske ve Türkçe karakter farkını yok sayan sadeleştirilmiş metin."""
    s = pd.Series([text]).str.replace(r"<\w+>", " ", regex=True)[0]
    s = s.replace("İ", "i").replace("I", "i").lower().translate(_ASCII)
    s = "".join("0" if c.isdigit() else c if c.isalnum() else " " for c in s)
    return " ".join("0" if set(w) == {"0"} else w for w in s.split())


def _letter_groups(templates):
    """Mesajları 3-5 harflik parçalarıyla temsil eder; iki satırın çarpımı benzerliktir (0-1)."""
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(templates)


def similarity_groups(templates, threshold: float) -> np.ndarray:
    """Birbirine çok benzeyen mesajlara aynı grup numarasını verir."""
    x = _letter_groups(templates)
    sim = (x @ x.T).tocsr()
    sim.data[sim.data < threshold] = 0
    sim.eliminate_zeros()
    return connected_components(sim, directed=False)[1]


def load_dataset(verbose: bool = True):
    """(veri seti, dolgu cümleleri) döndürür. Sütunlar: text, label, kind, source, category, train_only, group, fold."""
    df = pd.concat([_load_tsc(), _load_smishing_tr()], ignore_index=True)
    raw_count = len(df)
    df["template"] = df["text"].map(template)
    df = df[df["template"].str.len() > 2]
    # Aynı şablon iki farklı etiketle geçiyorsa hangisinin doğru olduğu belli değildir: ikisi de atılır.
    conflicting = df.groupby("template")["label"].transform("nunique") > 1
    df = df[~conflicting].sort_values("train_only", kind="stable").drop_duplicates("template").reset_index(drop=True)

    # "dolgu" saldırısının araya koyacağı zararsız cümleler veri setinden ayrılır; eğitim ve test için farklıdır.
    chat = df[(df["kind"] == "sohbet") & ~df["train_only"] & df["text"].str.len().between(20, 100)]
    filler = chat.sample(2 * cfg.N_FILLERS, random_state=cfg.SEED)
    df = df.drop(filler.index).reset_index(drop=True)
    fillers = {"egitim": filler["text"].tolist()[:cfg.N_FILLERS], "test": filler["text"].tolist()[cfg.N_FILLERS:]}

    df["group"] = similarity_groups(df["template"], cfg.DUPLICATE_SIMILARITY)
    df["fold"] = -1  # -1: yalnız eğitim
    real = np.flatnonzero(~df["train_only"].to_numpy())
    splitter = StratifiedGroupKFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
    for k, (_, test) in enumerate(splitter.split(real, df["kind"].iloc[real], df["group"].iloc[real])):
        df.loc[real[test], "fold"] = k
    if verbose:
        print(f"Ham satır: {raw_count} | çelişkili etiket: {int(conflicting.sum())} | temiz ve tekil: {len(df)} (+{len(filler)} dolgu cümlesi)")
        print(df.groupby(["source", "kind", "train_only"]).size().to_string())
    return df, fillers


def split(df: pd.DataFrame, k: int):
    """k. tur için (eğitim, doğrulama, test) satır numaraları.

    Yalnız eğitimde kullanılan mesajlardan, doğrulama veya testteki bir mesaja çok benzeyenler çıkarılır.
    """
    fold, group = df["fold"].to_numpy(), df["group"].to_numpy()
    test, val = np.flatnonzero(fold == k), np.flatnonzero(fold == (k + 1) % cfg.N_FOLDS)
    held_out = np.isin(group, group[np.r_[test, val]])
    train = np.flatnonzero(~np.isin(fold, [k, (k + 1) % cfg.N_FOLDS]) & ~held_out)
    return train, val, test


def training_similarity(df: pd.DataFrame) -> np.ndarray:
    """Her test mesajının, o turda eğitimde kullanılan en benzer mesaja benzerliği (0-1)."""
    x, out = _letter_groups(df["template"]), np.full(len(df), np.nan, np.float32)
    for k in range(cfg.N_FOLDS):
        train, _, test = split(df, k)
        out[test] = (x[test] @ x[train].T).max(axis=1).toarray().ravel()
    return out
