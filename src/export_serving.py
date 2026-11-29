# -*- coding: utf-8 -*-
"""导出线上推理所需的特征元数据。

模型训练时用了 pandas category，推理时必须用同一套类别顺序；
否则 LightGBM 会把类别 code 解释错。
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "application_behavior.csv"
OUT = ROOT / "models" / "feature_meta.json"


def main():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

    cats = {}
    for c in cat_cols:
        values = X[c].fillna("Missing").astype(str)
        uniq = sorted(values.unique().tolist())
        if "Missing" not in uniq:
            uniq.append("Missing")
        cats[c] = uniq

    med = {}
    for c in X.columns:
        if c not in cat_cols:
            v = X[c].median()
            med[c] = float(v) if pd.notna(v) else 0.0

    meta = {
        "model": "lightgbm_behavior_id",
        "feature_names": X.columns.tolist(),
        "categorical": cats,
        "numeric_median": med,
        "n_features": len(X.columns),
        "target_rate": float(df["TARGET"].mean()),
        "note": "个人项目演示，不是生产模型；概率仅用于离线评分示例。",
    }
    OUT.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)
    print("features", len(X.columns), "categorical", len(cat_cols))


if __name__ == "__main__":
    main()
