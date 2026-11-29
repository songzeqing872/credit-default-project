# -*- coding: utf-8 -*-
"""概率校准 + 分数分箱。

说明：
- 模型在 train 上训练，valid 用来早退/选模；
- 为演示校准，把 valid 再按 5:5 分层拆成 calibration/test；
- 这只是作品集里的近似做法，严格项目应单独留 calibration 集。
"""
from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORT = ROOT / "reports"
REPORT.mkdir(exist_ok=True)


def main():
    app = pd.read_csv(RAW / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    pred = pd.read_csv(REPORT / "preds_behavior_id.csv")
    df = app.merge(pred, on="SK_ID_CURR", how="inner")
    print("valid rows:", len(df))

    # 校准集 / 测试集各一半。
    cal, test = train_test_split(
        df, test_size=0.5, random_state=42, stratify=df["TARGET"]
    )

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(cal["prob"], cal["TARGET"])
    test = test.copy()
    test["prob_cal"] = iso.predict(test["prob"])

    metrics = {
        "n_cal": int(len(cal)),
        "n_test": int(len(test)),
        "auc_raw": float(roc_auc_score(test["TARGET"], test["prob"])),
        "auc_cal": float(roc_auc_score(test["TARGET"], test["prob_cal"])),
        "brier_raw": float(brier_score_loss(test["TARGET"], test["prob"])),
        "brier_cal": float(brier_score_loss(test["TARGET"], test["prob_cal"])),
        "logloss_raw": float(log_loss(test["TARGET"], test["prob"])),
        "logloss_cal": float(log_loss(test["TARGET"], test["prob_cal"])),
        "mean_pred_raw": float(test["prob"].mean()),
        "mean_pred_cal": float(test["prob_cal"].mean()),
        "bad_rate_test": float(test["TARGET"].mean()),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    (REPORT / "calibration_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 可靠性曲线。
    f_raw, m_raw = calibration_curve(test["TARGET"], test["prob"], n_bins=10, strategy="quantile")
    f_cal, m_cal = calibration_curve(test["TARGET"], test["prob_cal"], n_bins=10, strategy="quantile")
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    plt.plot(m_raw, f_raw, "o-", label="Raw")
    plt.plot(m_cal, f_cal, "s-", label="Isotonic")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed bad rate")
    plt.title("Calibration curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT / "calibration_curve.png", dpi=160)
    plt.close()

    # 分数分箱：按原始预测概率做十分位。
    test["bin"] = pd.qcut(test["prob"], 10, labels=False, duplicates="drop") + 1
    bins = test.groupby("bin").agg(
        n=("TARGET", "size"),
        bad_rate=("TARGET", "mean"),
        avg_pred=("prob", "mean"),
        min_pred=("prob", "min"),
        max_pred=("prob", "max"),
    ).reset_index()
    bins["lift"] = bins["bad_rate"] / test["TARGET"].mean()
    bins["bad_capture"] = bins["bad_rate"] * bins["n"] / test["TARGET"].sum()
    bins["cum_bad_capture"] = bins["bad_capture"].cumsum()
    bins["cum_n_share"] = bins["n"].cumsum() / len(test)
    print(bins.round(4).to_string(index=False))
    bins.to_csv(REPORT / "score_bins.csv", index=False, encoding="utf-8-sig")

    # 分箱坏账率图。
    plt.figure(figsize=(8, 4))
    plt.bar(bins["bin"], bins["bad_rate"], color="#2f6f9f")
    plt.axhline(test["TARGET"].mean(), color="red", linestyle="--", label="Overall bad rate")
    plt.xlabel("Score bin (low -> high risk)")
    plt.ylabel("Bad rate")
    plt.title("Bad rate by score bin")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT / "score_bins.png", dpi=160)
    plt.close()

    # 排序指标：坏账率是否随分箱上升。
    rho = bins["bin"].corr(bins["bad_rate"], method="spearman")
    print("spearman(bin, bad_rate):", round(float(rho), 4))
    # 最高风险的一档就是 top 10%，它的 bad_capture 不是累计值。
    top10_capture = float(bins.iloc[-1]["bad_capture"])
    print("top 10% bad capture:", round(top10_capture, 4))

    summary = {
        "spearman_bin_bad_rate": float(rho),
        "top10_bad_capture": top10_capture,
        "top10_lift": float(bins.iloc[-1]["lift"]),
    }
    (REPORT / "score_bins_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
