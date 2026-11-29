# -*- coding: utf-8 -*-
"""把 POS_CASH_balance 整理成“每个客户一条月度序列”。

输出：
- data/processed/pos_sequences.npz
  - ids: 客户 ID
  - X: (N, L, F) 序列，左侧补 0
  - lengths: 每个客户实际月份数
  - feature_names: F 个特征名
  - mean/std: 训练时可用的标准化统计量
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

L = 18  # 最近 18 个月，控制内存与训练时间


def main():
    usecols = [
        "SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE",
        "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
        "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF",
    ]
    df = pd.read_csv(RAW / "POS_CASH_balance.csv", usecols=usecols)
    print("raw:", df.shape)

    # 状态 one-hot；每个客户每月可能有多笔历史贷款，先按月聚合。
    status = pd.get_dummies(df["NAME_CONTRACT_STATUS"], prefix="status")
    df = pd.concat([df, status], axis=1)
    status_cols = [c for c in df.columns if c.startswith("status_")]

    g = df.groupby(["SK_ID_CURR", "MONTHS_BALANCE"], sort=False).agg(
        dpd_max=("SK_DPD", "max"),
        dpd_mean=("SK_DPD", "mean"),
        dpd_def_max=("SK_DPD_DEF", "max"),
        dpd_def_mean=("SK_DPD_DEF", "mean"),
        future_mean=("CNT_INSTALMENT_FUTURE", "mean"),
        future_min=("CNT_INSTALMENT_FUTURE", "min"),
        inst_mean=("CNT_INSTALMENT", "mean"),
        n_rows=("SK_ID_PREV", "size"),
        n_prev=("SK_ID_PREV", "nunique"),
    ).reset_index()

    # 状态占比：状态 one-hot 的月度均值。
    st = df.groupby(["SK_ID_CURR", "MONTHS_BALANCE"], sort=False)[status_cols].mean().reset_index()
    g = g.merge(st, on=["SK_ID_CURR", "MONTHS_BALANCE"], how="left")

    # 逾期比例：当月是否存在 DPD>0 的记录。
    dpd_flag = df.assign(dpd_flag=(df["SK_DPD"] > 0).astype("int8"))
    flag = dpd_flag.groupby(["SK_ID_CURR", "MONTHS_BALANCE"], sort=False)["dpd_flag"].mean().reset_index()
    g = g.merge(flag, on=["SK_ID_CURR", "MONTHS_BALANCE"], how="left")

    g = g.sort_values(["SK_ID_CURR", "MONTHS_BALANCE"]).reset_index(drop=True)
    feat_cols = [c for c in g.columns if c not in ("SK_ID_CURR", "MONTHS_BALANCE")]
    # 月度聚合里可能有全缺失的列（如未来期数），补 0，避免 NaN 进入模型。
    g[feat_cols] = g[feat_cols].fillna(0.0)
    print("monthly rows:", g.shape, "features:", len(feat_cols))
    print(feat_cols)

    ids = g["SK_ID_CURR"].drop_duplicates().to_numpy()
    n = len(ids)
    F = len(feat_cols)
    X = np.zeros((n, L, F), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int32)

    # 逐客户填充：取最近 L 个月，左侧补 0。
    for i, (cid, sub) in enumerate(g.groupby("SK_ID_CURR", sort=False)):
        arr = sub[feat_cols].to_numpy(dtype=np.float32)
        if len(arr) > L:
            arr = arr[-L:]
        k = len(arr)
        X[i, L - k:, :] = arr
        lengths[i] = k

    # 只用有效时间步计算标准化统计量（补的 0 不参与）。
    mask = np.zeros((n, L), dtype=bool)
    for i, k in enumerate(lengths):
        mask[i, L - k:] = True
    vals = X[mask]
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    std[std < 1e-6] = 1.0

    out = PROCESSED / "pos_sequences.npz"
    np.savez_compressed(
        out, ids=ids, X=X, lengths=lengths,
        feature_names=np.array(feat_cols), mean=mean, std=std,
    )
    print("saved:", out)
    print("X:", X.shape, "length mean:", lengths.mean().round(2))


if __name__ == "__main__":
    main()
