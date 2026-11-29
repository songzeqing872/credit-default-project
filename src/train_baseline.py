# -*- coding: utf-8 -*-
"""LightGBM 基线：只用 application_train，先验证整条建模管线。

这一版故意不加入历史行为序列，目的是先得到可对比的基线：
- 数据切分：分层随机切分（后续会换成年份/ID 外推的 OOT）
- 特征：数值中位数填充，类别转 category，交给 LightGBM 原生处理
- 指标：AUC、KS、PR-AUC
"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORT = ROOT / "reports"
MODEL_DIR = ROOT / "models"
REPORT.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

SEED = 42
TARGET = "TARGET"


def ks_score(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["random", "id"], default="random",
                        help="random=分层随机；id=按 SK_ID_CURR 排序做近似 OOT")
    parser.add_argument("--data", default=str(RAW / "application_train.csv"),
                        help="训练数据 CSV；默认 application_train.csv")
    parser.add_argument("--tag", default="application",
                        help="实验标签，用于结果文件名")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    print("raw shape:", df.shape)

    # 1. 特征/标签拆分。ID 不参与建模，TARGET 是标签。
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, "SK_ID_CURR"])

    # 2. 类别列：非数值列都按类别处理；缺失填 Missing。
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = X[c].fillna("Missing").astype("category")

    # 3. 切分 + 数值填充。中位数只用训练集算，避免验证集信息泄漏。
    num_cols = [c for c in X.columns if c not in cat_cols]
    if args.split == "id":
        # Home Credit 没有真实申请日期；用 SK_ID_CURR 顺序做近似时间外推。
        order = df["SK_ID_CURR"].sort_values().index
        cut = int(len(order) * 0.8)
        tr_idx, va_idx = order[:cut], order[cut:]
        X_train, X_valid = X.loc[tr_idx], X.loc[va_idx]
        y_train, y_valid = y.loc[tr_idx], y.loc[va_idx]
    else:
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y
        )
    for c in num_cols:
        med = X_train[c].median()
        X_train[c] = X_train[c].fillna(med)
        X_valid[c] = X_valid[c].fillna(med)

    valid_ids = df.loc[X_valid.index, "SK_ID_CURR"].to_numpy()
    print("train/valid:", X_train.shape, X_valid.shape)
    print("bad rate train/valid:", round(y_train.mean(), 4), round(y_valid.mean(), 4))

    # 4. LightGBM：AUC 为目标，早停防止过拟合。
    model = LGBMClassifier(
        objective="binary",
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_X=X_valid,
        eval_y=y_valid,
        eval_metric="auc",
        callbacks=[early_stopping(100, verbose=False)],
    )

    # 5. 评估：AUC 看排序，KS 看风控区分度，PR-AUC 看少数类。
    prob = model.predict_proba(X_valid)[:, 1]
    metrics = {
        "model": f"lightgbm_{args.tag}_{args.split}",
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
        "bad_rate_train": float(y_train.mean()),
        "bad_rate_valid": float(y_valid.mean()),
        "auc": float(roc_auc_score(y_valid, prob)),
        "ks": ks_score(y_valid, prob),
        "pr_auc": float(average_precision_score(y_valid, prob)),
        "best_iteration": int(model.best_iteration_ or 0),
        "n_features": int(X_train.shape[1]),
        "n_categorical": len(cat_cols),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    (REPORT / f"baseline_metrics_{args.tag}_{args.split}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame({"SK_ID_CURR": valid_ids, "prob": prob}).to_csv(
        REPORT / f"preds_{args.tag}_{args.split}.csv", index=False
    )

    # 6. 特征重要性，便于后面做特征筛选和解释。
    imp = pd.DataFrame({
        "feature": X_train.columns,
        "gain": model.booster_.feature_importance(importance_type="gain"),
        "split": model.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    imp.to_csv(REPORT / f"baseline_feature_importance_{args.tag}_{args.split}.csv", index=False, encoding="utf-8-sig")
    print("\nTop 15 features:")
    print(imp.head(15).to_string(index=False))

    model_path = MODEL_DIR / f"baseline_lgbm_{args.tag}_{args.split}.txt"
    model.booster_.save_model(str(model_path))
    print("\nsaved:", model_path)


if __name__ == "__main__":
    main()
