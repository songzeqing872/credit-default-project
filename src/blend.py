# -*- coding: utf-8 -*-
"""把 LightGBM 与 GRU 的验证集预测做简单融合。"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
RAW = ROOT / "data" / "raw"


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def main():
    app = pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    lgb = pd.read_csv(REPORT / "preds_behavior_id.csv")
    gru = pd.read_csv(REPORT / "preds_gru_static.csv")
    df = app.merge(lgb, on="SK_ID_CURR", how="inner").merge(gru, on="SK_ID_CURR", how="inner", suffixes=("_lgb", "_gru"))
    print("merged:", df.shape)

    y = df["TARGET"].values
    p_lgb = df["prob_lgb"].values
    p_gru = df["prob_gru"].values

    # 排序融合，避免两个模型概率尺度不同。
    r_lgb = rankdata(p_lgb) / len(df)
    r_gru = rankdata(p_gru) / len(df)
    p_blend = 0.5 * r_lgb + 0.5 * r_gru

    rows = []
    for name, p in [("lightgbm", p_lgb), ("gru", p_gru), ("blend_rank", p_blend)]:
        row = {
            "model": name,
            "auc": float(roc_auc_score(y, p)),
            "ks": ks(y, p),
            "pr_auc": float(average_precision_score(y, p)),
        }
        rows.append(row)
        print(row)

    pd.DataFrame(rows).to_csv(REPORT / "blend_metrics.csv", index=False)
    print("saved:", REPORT / "blend_metrics.csv")


if __name__ == "__main__":
    main()
