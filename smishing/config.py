"""Projenin bütün ayarları tek yerde."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
# BERT vektörleri büyük (1-2 GB) olduğu için proje klasörünün dışında tutulur.
CACHE_DIR = Path(os.environ.get("SMISHING_CACHE", Path.home() / ".cache" / "smishing-tespit"))

# --- Veri ---
TSC_PATH = DATA_DIR / "TurkishSMSCollection.csv"
STR_COMMIT = "faca1871b4eaa2dd55e45f6d8c7c44fd7788fc68"
STR_URL = f"https://raw.githubusercontent.com/esadozkan/smishing-tr/{STR_COMMIT}/data/processed"
STR_SHA256 = {
    "train.jsonl": "406de0470e3276a195b9f76ce1abf381d8ba717eb79082bc1d3af179c37b98ef",
    "val.jsonl": "2e9a2a1c0ed4fbe4b2f051aefd8cf712c90b43d7c585890e2ccbbcb83f2aee83",
    "test.jsonl": "e67ca047736070884053aa17c72e15c5bda75b4e637f5cd87e787daf755d7d11",
}
DUPLICATE_SIMILARITY = 0.80  # bu benzerliğin üstündeki mesajlar aynı bölmede kalır
N_FILLERS = 150              # "dolgu" saldırısı için ayrılan zararsız cümle sayısı (eğitim ve test için ayrı ayrı)
N_FOLDS = 5
SEED = 42

# --- Metin ---
BERT_MODEL = "dbmdz/bert-base-turkish-cased"
BERT_DIM = 768
MAX_TOKENS = 128

# --- Model ---
CNN_FILTERS = 128
KERNEL_SIZES = (1, 3, 5)
LSTM_HIDDEN = 64
META_HIDDEN = 32
DROPOUT = 0.4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 64
EPOCHS = 8

N_COPIES = 1                 # eğitimde her mesajın kaç bozulmuş kopyası olacak

# --- Eşik ---
FN_COST = 2.0                # kaçan bir tehdit, yanlış alarmdan iki kat pahalı
FP_COST = 1.0
THREAT_SHARE = 0.25          # akışta her 4 mesajdan biri tehdit
