"""Eğitilmiş modelle tek tek mesaj puanlama."""
import json

import numpy as np
import torch

from . import config as cfg
from .encoder import DEVICE, Encoder
from .model import SmishingNet
from .text import meta_features, normalize


class Detector:
    def __init__(self):
        settings = json.loads((cfg.MODEL_DIR / "model.json").read_text(encoding="utf-8"))
        self.threshold = settings.get("threshold", 0.5)
        self.encoder = Encoder()
        self.model = SmishingNet().to(DEVICE).eval()
        self.model.load_state_dict(torch.load(cfg.MODEL_DIR / "smishing_net.pt", map_location=DEVICE, weights_only=True))

    @torch.inference_mode()
    def score(self, messages) -> np.ndarray:
        """Her mesaj için 0-1 arası tehdit skoru (spam veya smishing olma olasılığı)."""
        texts = [normalize(m) for m in messages]
        meta = torch.from_numpy(np.stack([meta_features(t) for t in texts])).to(DEVICE)
        out = np.zeros(len(texts), dtype=np.float32)
        for rows, vectors, mask in self.encoder.batches(texts):
            out[rows] = torch.sigmoid(self.model(vectors, mask, meta[torch.as_tensor(rows.copy())])).cpu().numpy()
        return out
