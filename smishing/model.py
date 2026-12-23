"""CNN-BiLSTM + sayısal özellikler (late fusion) ve eğitim döngüsü."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from . import config as cfg
from .encoder import DEVICE
from .text import META_FEATURES


class SmishingNet(nn.Module):
    def __init__(self, use_text: bool = True, use_meta: bool = True):
        super().__init__()
        self.use_text, self.use_meta = use_text, use_meta
        # 1. kanal: CNN 1, 3 ve 5 kelime parçalık kalıpları, BiLSTM bunların sırasını ve bağlamını öğrenir
        self.convs = nn.ModuleList(nn.Conv1d(cfg.BERT_DIM, cfg.CNN_FILTERS, k, padding="same") for k in cfg.KERNEL_SIZES)
        self.lstm = nn.LSTM(cfg.CNN_FILTERS * len(cfg.KERNEL_SIZES), cfg.LSTM_HIDDEN, batch_first=True, bidirectional=True)
        # 2. kanal: sayısal özellikler. Ortalama ve sapma yalnız eğitim verisinden gelir ve modelle saklanır.
        self.register_buffer("meta_mean", torch.zeros(len(META_FEATURES)))
        self.register_buffer("meta_std", torch.ones(len(META_FEATURES)))
        self.meta = nn.Sequential(nn.Linear(len(META_FEATURES), cfg.META_HIDDEN), nn.ReLU())
        self.head = nn.Sequential(
            nn.Dropout(cfg.DROPOUT), nn.Linear(2 * cfg.LSTM_HIDDEN + cfg.META_HIDDEN, 64), nn.ReLU(),
            nn.Dropout(cfg.DROPOUT), nn.Linear(64, 1),
        )
        self.drop = nn.Dropout(cfg.DROPOUT)

    def forward(self, vectors, mask, meta):
        text = meta.new_zeros(len(meta), 2 * cfg.LSTM_HIDDEN)
        numbers = meta.new_zeros(len(meta), cfg.META_HIDDEN)
        if self.use_text:
            x = (vectors.float() * mask.unsqueeze(-1)).transpose(1, 2)  # boş konumlar CNN'e karışmasın
            x = torch.cat([torch.relu(conv(x)) for conv in self.convs], dim=1).transpose(1, 2)
            packed = pack_padded_sequence(self.drop(x), mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
            x, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=mask.shape[1])
            text = x.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(1)  # boş konumlar hariç en güçlü sinyal
        if self.use_meta:
            numbers = self.meta((meta - self.meta_mean) / self.meta_std)
        return self.head(torch.cat([text, numbers], dim=1)).squeeze(1)  # late fusion


@torch.inference_mode()
def predict(model, store, meta, rows, batch_size: int = 256) -> np.ndarray:
    """Seçilen satırlar için 0-1 arası tehdit skorları."""
    model.eval()
    rows, out = np.asarray(rows), []
    for i in range(0, len(rows), batch_size):
        r = rows[i:i + batch_size]
        out.append(torch.sigmoid(model(*store.batch(r), torch.from_numpy(meta[r]).to(DEVICE))).cpu().numpy())
    return np.concatenate(out)


def train_model(store, meta, labels, rows, seed: int = cfg.SEED, verbose: bool = False, **options) -> SmishingNet:
    """Sabit sayıda tur eğitir. Öğrenme hızı sona doğru sıfıra iner, böylece sonuç son adımların gürültüsüne bağlı kalmaz."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmishingNet(**options).to(DEVICE)
    model.meta_mean.copy_(torch.from_numpy(meta[rows].mean(0)))
    model.meta_std.copy_(torch.from_numpy(meta[rows].std(0) + 1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    steps = cfg.EPOCHS * int(np.ceil(len(rows) / cfg.BATCH_SIZE))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.LEARNING_RATE, total_steps=steps, pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(cfg.EPOCHS):
        total, order = 0.0, rng.permutation(rows)
        for i in range(0, len(order), cfg.BATCH_SIZE):
            r = order[i:i + cfg.BATCH_SIZE]
            loss = loss_fn(model(*store.batch(r), torch.from_numpy(meta[r]).to(DEVICE)), torch.from_numpy(labels[r]).float().to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(r)
        if verbose:
            print(f"  tur {epoch + 1}/{cfg.EPOCHS} | eğitim kaybı {total / len(order):.4f}")
    return model.eval()
