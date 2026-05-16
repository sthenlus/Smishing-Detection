import numpy as np
import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

DEVICE = torch.device("cpu")
DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
DROPOUT = 0.5
CNN_FILTERS = 64
LSTM_HIDDEN = 64
EMBED_DIM = 768
META_DIM = 8
WEIGHT_DECAY = 0.01

print("=" * 60)
print("ADIM 3: CNN-BiLSTM Model Egitimi (Overfitting Korumali)")
print("=" * 60)
print(f"Dropout: {DROPOUT}, Weight Decay: {WEIGHT_DECAY}")

with open(f"{DATA_DIR}/data_splits.pkl", "rb") as f:
    splits = pickle.load(f)

y_train = np.array(splits["y_train"], dtype=np.float32)
y_val = np.array(splits["y_val"], dtype=np.float32)
y_test = np.array(splits["y_test"], dtype=np.float32)

meta_train = splits["meta_train"].astype(np.float32)
meta_val = splits["meta_val"].astype(np.float32)
meta_test = splits["meta_test"].astype(np.float32)

train_emb = np.load(f"{DATA_DIR}/train_embeddings.npy").astype(np.float32)
val_emb = np.load(f"{DATA_DIR}/val_embeddings.npy").astype(np.float32)
test_emb = np.load(f"{DATA_DIR}/test_embeddings.npy").astype(np.float32)

print(f"Train: {len(train_emb)}, Val: {len(val_emb)}, Test: {len(test_emb)}")

class SMSDataset(Dataset):
    def __init__(self, embeddings, meta, labels):
        self.embeddings = torch.tensor(embeddings).unsqueeze(-1)
        self.meta = torch.tensor(meta)
        self.labels = torch.tensor(labels)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.embeddings[idx], self.meta[idx], self.labels[idx]

train_ds = SMSDataset(train_emb, meta_train, y_train)
val_ds = SMSDataset(val_emb, meta_val, y_val)
test_ds = SMSDataset(test_emb, meta_test, y_test)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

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

model = CNNBiLSTMClassifier().to(DEVICE)
print(f"Parametre: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
criterion = nn.BCELoss()

history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
best_val_f1 = 0.0
best_model_path = f"{MODEL_DIR}/best_cnn_bilstm.pt"

print(f"\nEgitim basliyor ({EPOCHS} epoch)...\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for emb, meta, labels in train_loader:
        emb, meta, labels = emb.to(DEVICE), meta.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(emb, meta), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for emb, meta, labels in val_loader:
            emb, meta, labels = emb.to(DEVICE), meta.to(DEVICE), labels.to(DEVICE)
            preds = model(emb, meta)
            loss = criterion(preds, labels)
            val_loss += loss.item()
            all_preds.extend((preds.cpu() > 0.5).int().tolist())
            all_labels.extend(labels.cpu().int().tolist())

    val_loss /= len(val_loader)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_f1"].append(val_f1)

    print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), best_model_path)
        print(f"   💾 Kaydedildi (F1: {best_val_f1:.4f})")

# Test
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()

all_probs, all_preds, all_labels = [], [], []
with torch.no_grad():
    for emb, meta, labels in test_loader:
        emb, meta, labels = emb.to(DEVICE), meta.to(DEVICE), labels.to(DEVICE)
        probs = model(emb, meta).cpu()
        preds = (probs > 0.5).int()
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().int().tolist())

print(f"\n{'='*60}")
print("TEST SONUCLARI")
print("=" * 60)
print(classification_report(all_labels, all_preds, target_names=["Normal", "Spam"]))

np.save(f"{DATA_DIR}/test_probs.npy", np.array(all_probs))
np.save(f"{DATA_DIR}/test_labels.npy", np.array(all_labels))
with open(f"{DATA_DIR}/history.pkl", "wb") as f:
    pickle.dump(history, f)

print("ADIM 3 TAMAMLANDI")
