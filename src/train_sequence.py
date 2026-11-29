# -*- coding: utf-8 -*-
"""静态特征 + POS_CASH 月度序列的 GRU 模型。

对照：src/train_baseline.py 的 LightGBM（静态 + 聚合特征）。
本脚本只使用静态特征 + 原始月度序列，便于看序列模型是否带来增量。
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORT = ROOT / "reports"
MODEL_DIR = ROOT / "models"
REPORT.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

SEED = 42
TARGET = "TARGET"
BATCH = 1024
EPOCHS = 6
LR = 1e-3
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def ks_score(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


class SeqDataset(Dataset):
    def __init__(self, static, seq, lengths, y):
        self.static = torch.tensor(static, dtype=torch.float32)
        self.seq = torch.tensor(seq, dtype=torch.float32)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.static[i], self.seq[i], self.lengths[i], self.y[i]


class Model(nn.Module):
    def __init__(self, static_dim, seq_dim, hidden=64):
        super().__init__()
        self.static = nn.Sequential(
            nn.Linear(static_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, hidden), nn.ReLU(),
        )
        self.gru = nn.GRU(seq_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, static, seq, lengths):
        s = self.static(static)
        # 左侧补 0；pack 需要 CPU 上的长度，且长度至少 1。
        lens = lengths.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            seq, lens, batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)
        g = h[-1]
        x = torch.cat([s, g], dim=1)
        return self.head(x).squeeze(1)


def load_static():
    # 使用已经聚合好的行为特征，让 GRU 与 LightGBM 行为基线可比；
    # 序列模型额外拿到原始月度序列。
    data_path = PROCESSED / "application_behavior.csv"
    app = pd.read_csv(data_path if data_path.exists() else RAW / "application_train.csv")
    y = app[TARGET].astype(int).values
    ids = app["SK_ID_CURR"].values
    X = app.drop(columns=[TARGET, "SK_ID_CURR"])
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    # 类别 one-hot；缺失单独一列。
    dummies = pd.get_dummies(X[cat_cols], dummy_na=True, dtype=np.float32)
    num = X.drop(columns=cat_cols).astype(np.float32)
    return ids, num, dummies, y


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    ids, num, dummies, y = load_static()
    seq_data = np.load(PROCESSED / "pos_sequences.npz", allow_pickle=True)
    seq_ids = seq_data["ids"]
    seq_X = seq_data["X"]
    seq_len = seq_data["lengths"]

    # 1. 按 SK_ID_CURR 排序做近似 OOT；和 LightGBM 基线口径一致。
    order = np.argsort(ids)
    cut = int(len(order) * 0.8)
    tr_idx, va_idx = order[:cut], order[cut:]
    tr_ids, va_ids = ids[tr_idx], ids[va_idx]

    # 2. 数值特征：只用训练集中位数/均值/标准差。
    num = num.fillna(num.iloc[tr_idx].median())
    mu = num.iloc[tr_idx].mean()
    sd = num.iloc[tr_idx].std().replace(0, 1)
    num = (num - mu) / sd

    static = pd.concat([num, dummies], axis=1).astype(np.float32).values

    # 3. 序列对齐 + 标准化。
    id_to_seq = {int(cid): i for i, cid in enumerate(seq_ids)}

    def make_seq(customer_ids):
        out = np.zeros((len(customer_ids), seq_X.shape[1], seq_X.shape[2]), dtype=np.float32)
        lens = np.zeros(len(customer_ids), dtype=np.int64)
        for j, cid in enumerate(customer_ids):
            k = id_to_seq.get(int(cid))
            if k is not None:
                out[j] = seq_X[k]
                lens[j] = seq_len[k]
        return out, lens

    seq_tr_raw, len_tr = make_seq(tr_ids)
    seq_va_raw, len_va = make_seq(va_ids)

    # 只用训练集的“有效时间步”计算均值/方差，验证集不参与。
    L = seq_tr_raw.shape[1]
    mask_tr = np.arange(L)[None, :] >= (L - len_tr[:, None])
    vals = seq_tr_raw[mask_tr]
    seq_mean = vals.mean(axis=0)
    seq_std = vals.std(axis=0)
    seq_std[seq_std < 1e-6] = 1.0

    seq_tr = (seq_tr_raw - seq_mean.reshape(1, 1, -1)) / seq_std.reshape(1, 1, -1)
    seq_va = (seq_va_raw - seq_mean.reshape(1, 1, -1)) / seq_std.reshape(1, 1, -1)
    # 补出来的位置保持 0，不把“填充”变成非零信号。
    seq_tr[~mask_tr] = 0.0
    mask_va = np.arange(L)[None, :] >= (L - len_va[:, None])
    seq_va[~mask_va] = 0.0
    np.savez(REPORT / "sequence_scaler.npz", mean=seq_mean, std=seq_std)

    tr_ds = SeqDataset(static[tr_idx], seq_tr, len_tr, y[tr_idx])
    va_ds = SeqDataset(static[va_idx], seq_va, len_va, y[va_idx])
    tr_loader = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    print("device:", DEVICE)
    print("static/seq shapes:", static.shape, seq_tr.shape)
    print("train/valid:", len(tr_ds), len(va_ds))

    model = Model(static.shape[1], seq_tr.shape[2]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for s, q, l, t in tr_loader:
            s, q, l, t = s.to(DEVICE), q.to(DEVICE), l.to(DEVICE), t.to(DEVICE)
            opt.zero_grad()
            logit = model(s, q, l)
            loss = loss_fn(logit, t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(t)

        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for s, q, l, t in va_loader:
                s, q, l = s.to(DEVICE), q.to(DEVICE), l.to(DEVICE)
                p = torch.sigmoid(model(s, q, l)).cpu().numpy()
                probs.append(p)
                labels.append(t.numpy())
        probs = np.concatenate(probs)
        labels = np.concatenate(labels)
        auc = roc_auc_score(labels, probs)
        ks = ks_score(labels, probs)
        print(f"epoch {epoch}: loss={total/len(tr_ds):.4f} auc={auc:.4f} ks={ks:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_probs = probs

    model.load_state_dict(best_state)
    metrics = {
        "model": "gru_static",
        "n_train": int(len(tr_ds)),
        "n_valid": int(len(va_ds)),
        "bad_rate_train": float(y[tr_idx].mean()),
        "bad_rate_valid": float(y[va_idx].mean()),
        "auc": float(roc_auc_score(y[va_idx], best_probs)),
        "ks": ks_score(y[va_idx], best_probs),
        "pr_auc": float(average_precision_score(y[va_idx], best_probs)),
        "seq_shape": list(seq_tr.shape),
        "static_dim": int(static.shape[1]),
        "device": str(DEVICE),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    (REPORT / "sequence_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame({"SK_ID_CURR": va_ids, "prob": best_probs}).to_csv(
        REPORT / "preds_gru_static.csv", index=False
    )
    torch.save(best_state, MODEL_DIR / "gru_static.pt")
    print("saved:", MODEL_DIR / "gru_static.pt")


if __name__ == "__main__":
    main()
