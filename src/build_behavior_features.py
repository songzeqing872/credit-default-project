# -*- coding: utf-8 -*-
"""把 POS_CASH_balance 聚合成每个客户的行为特征。

原始表是“每个客户、每笔历史贷款、每个月一行”，不能直接喂给模型；
先聚合成一行一个客户，再和 application_train 合并。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


def main():
    # 只读需要的列，降低内存。
    usecols = [
        "SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE",
        "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
        "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF",
    ]
    df = pd.read_csv(RAW / "POS_CASH_balance.csv", usecols=usecols)
    print("POS_CASH shape:", df.shape)

    # 状态 one-hot，后面算占比。
    status = pd.get_dummies(df["NAME_CONTRACT_STATUS"], prefix="pos_status")
    df = pd.concat([df, status], axis=1)

    # 基础聚合：一行一个客户。
    agg = df.groupby("SK_ID_CURR").agg(
        pos_n_rows=("SK_ID_PREV", "size"),
        pos_n_prev=("SK_ID_PREV", "nunique"),
        pos_months_min=("MONTHS_BALANCE", "min"),
        pos_months_max=("MONTHS_BALANCE", "max"),
        pos_inst_mean=("CNT_INSTALMENT", "mean"),
        pos_future_mean=("CNT_INSTALMENT_FUTURE", "mean"),
        pos_future_min=("CNT_INSTALMENT_FUTURE", "min"),
        pos_dpd_max=("SK_DPD", "max"),
        pos_dpd_mean=("SK_DPD", "mean"),
        pos_dpd_def_max=("SK_DPD_DEF", "max"),
        pos_dpd_def_mean=("SK_DPD_DEF", "mean"),
    ).reset_index()

    # 逾期比例：有 DPD 的记录占比。
    agg["pos_dpd_gt0_ratio"] = df.assign(x=(df["SK_DPD"] > 0).astype(int)).groupby("SK_ID_CURR")["x"].mean().values
    agg["pos_dpd_def_gt0_ratio"] = df.assign(x=(df["SK_DPD_DEF"] > 0).astype(int)).groupby("SK_ID_CURR")["x"].mean().values

    # 状态占比。
    status_cols = [c for c in df.columns if c.startswith("pos_status_")]
    status_ratio = df.groupby("SK_ID_CURR")[status_cols].mean().reset_index()
    agg = agg.merge(status_ratio, on="SK_ID_CURR", how="left")

    # 最近一个月的状态：先按客户+月份排序，取每个客户最后一行。
    last = df.sort_values(["SK_ID_CURR", "MONTHS_BALANCE"]).groupby("SK_ID_CURR").tail(1)
    last = last[["SK_ID_CURR", "SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS"]]
    last = last.rename(columns={
        "SK_DPD": "pos_dpd_last",
        "SK_DPD_DEF": "pos_dpd_def_last",
        "CNT_INSTALMENT_FUTURE": "pos_future_last",
        "NAME_CONTRACT_STATUS": "pos_status_last",
    })
    agg = agg.merge(last, on="SK_ID_CURR", how="left")

    # 第一行与最后一行 DPD 的差，表示趋势。
    first = df.sort_values(["SK_ID_CURR", "MONTHS_BALANCE"]).groupby("SK_ID_CURR").head(1)
    first = first[["SK_ID_CURR", "SK_DPD"]].rename(columns={"SK_DPD": "pos_dpd_first"})
    agg = agg.merge(first, on="SK_ID_CURR", how="left")
    agg["pos_dpd_trend"] = agg["pos_dpd_last"] - agg["pos_dpd_first"]
    agg = agg.drop(columns=["pos_dpd_first"])

    # 历史申请数量：来自 previous_application，先做一个简单计数。
    prev = pd.read_csv(RAW / "previous_application.csv", usecols=["SK_ID_CURR"])
    prev_count = prev.groupby("SK_ID_CURR").size().rename("prev_n_apps").reset_index()
    agg = agg.merge(prev_count, on="SK_ID_CURR", how="left")

    # 合并静态表。
    app = pd.read_csv(RAW / "application_train.csv")
    out = app.merge(agg, on="SK_ID_CURR", how="left")
    print("merged shape:", out.shape)

    out.to_csv(PROCESSED / "application_behavior.csv", index=False)
    print("saved:", PROCESSED / "application_behavior.csv")


if __name__ == "__main__":
    main()
