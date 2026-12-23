"""BERTurk: her mesajı, her kelime parçası için 768 sayılık bir vektör DİZİSİNE çevirir.

Yalnız [CLS] vektörü alınsaydı CNN ve BiLSTM'in üzerinde gezeceği bir dizi kalmazdı.
"""
import hashlib

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from . import config as cfg

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Encoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.BERT_MODEL)
        self.bert = AutoModel.from_pretrained(cfg.BERT_MODEL).to(DEVICE).eval()

    @torch.inference_mode()
    def batches(self, texts, batch_size: int = 32):
        """(satır numaraları, vektörler, maske) üretir. Uzundan kısaya gider: bellek baştan ayrılıp hep yeniden kullanılır."""
        order = np.argsort([-len(t) for t in texts], kind="stable")
        for start in range(0, len(texts), batch_size):
            rows = order[start:start + batch_size]
            enc = self.tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=cfg.MAX_TOKENS, return_tensors="pt").to(DEVICE)
            yield rows, self.bert(**enc).last_hidden_state, enc["attention_mask"].bool()


class TokenStore:
    """Bütün mesajların vektörlerini tek dosyada tutar; ikinci çalıştırmada BERT'e gerek kalmaz."""

    def __init__(self, texts):
        key = hashlib.sha256("\x00".join([cfg.BERT_MODEL, str(cfg.MAX_TOKENS), *texts]).encode()).hexdigest()[:16]
        cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        vec_path, len_path = cfg.CACHE_DIR / f"{key}.vectors.npy", cfg.CACHE_DIR / f"{key}.offsets.npy"
        if not len_path.exists():
            encoder = Encoder()
            parts, lengths = [None] * len(texts), np.zeros(len(texts), dtype=np.int64)
            for rows, hidden, mask in encoder.batches(texts):
                hidden, n = hidden.to(torch.float16).cpu().numpy(), mask.sum(1).cpu().numpy()
                for j, i in enumerate(rows):
                    parts[i], lengths[i] = hidden[j, :n[j]].copy(), n[j]
            del encoder  # eğitim sırasında BERT'e gerek yok, belleği boşalt
            np.save(vec_path, np.concatenate(parts))
            np.save(len_path, np.r_[0, np.cumsum(lengths)])  # en son yazılır: dosya varsa önbellek tamdır
            del parts
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        self.vectors, self.offsets = torch.from_numpy(np.load(vec_path)), torch.from_numpy(np.load(len_path))
        if DEVICE == "cuda" and self.vectors.nbytes < 0.6 * torch.cuda.mem_get_info()[0]:
            self.vectors = self.vectors.cuda()  # ekran kartına sığıyorsa eğitim birkaç kat hızlanır

    def batch(self, rows):
        """Seçilen satırları aynı uzunluğa tamamlayıp (vektörler, maske) döndürür."""
        rows = torch.as_tensor(np.asarray(rows))
        start, length = self.offsets[rows], self.offsets[rows + 1] - self.offsets[rows]
        position = torch.arange(int(length.max()))
        mask = position < length[:, None]
        index = (start[:, None] + position).clamp(max=len(self.vectors) - 1)
        return self.vectors[index.to(self.vectors.device)].to(DEVICE), mask.to(DEVICE)
