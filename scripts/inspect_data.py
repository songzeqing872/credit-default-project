# -*- coding: utf-8 -*-
"""检查 Home Credit 数据是否下载完整，并输出基本概况。"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORT = ROOT / "reports" / "data_overview.md"

FILES = [
    "application_train.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
]


def main():
    print("data dir:", RAW)
    missing = [f for f in FILES if not (RAW / f).exists()]
    if missing:
        print("缺少文件：")
        for f in missing:
            print(" -", f)
        print("\n先按 data/README.md 下载，再运行本脚本。")
        return

    app = pd.read_csv(RAW / "application_train.csv")
    print("\napplication_train:", app.shape)
    print("TARGET 分布：")
    print(app["TARGET"].value_counts(normalize=True).round(4))
    print("\n缺失最多的 10 列：")
    print(app.isna().mean().sort_values(ascending=False).head(10).round(4))

    lines = []
    lines.append("# 数据概况\n")
    lines.append(f"- application_train: {app.shape[0]} 行, {app.shape[1]} 列")
    lines.append(f"- 坏样本率: {app['TARGET'].mean():.4f}")
    lines.append("\n## 缺失最多的列\n")
    for col, rate in app.isna().mean().sort_values(ascending=False).head(15).items():
        lines.append(f"- {col}: {rate:.2%}")

    for f in FILES[1:]:
        df = pd.read_csv(RAW / f, nrows=5)
        full = pd.read_csv(RAW / f, usecols=[0])
        print(f"{f}: {len(full)} 行, {df.shape[1]} 列")
        lines.append(f"- {f}: {len(full)} 行, {df.shape[1]} 列")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n已写入", REPORT)


if __name__ == "__main__":
    main()
