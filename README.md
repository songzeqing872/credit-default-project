# 信用违约预测：静态特征 + 行为序列

个人项目，目标是用公开数据完成一套可复现的信用风险建模流程：数据检查、LightGBM 基线、POS_CASH 行为特征、GRU 序列模型、概率校准、分数分箱和 FastAPI 评分。

> 说明：这是个人学习/作品集项目，不是生产系统；所有指标来自本地实验，数据来自 Kaggle 公开比赛。

## 1. 问题

给一笔信贷申请，预测客户未来是否违约（TARGET=1），输出违约概率 PD。

业务上关心：

- 排序：高风险客户是否排在前面（AUC/KS）；
- 概率：PD 是否接近真实坏账率（Brier/校准）；
- 决策：top 10% 能捕获多少坏样本（lift/capture）；
- 可解释：哪些静态/行为特征在起作用。

## 2. 数据

Kaggle Home Credit Default Risk：

https://www.kaggle.com/c/home-credit-default-risk

使用文件：

- application_train.csv：307,511 行，122 列，坏样本率 8.07%；
- previous_application.csv：1,670,214 行；
- POS_CASH_balance.csv：10,001,358 行。

原始数据不提交 Git，下载方式见 data/README.md。

## 3. 方法

### 3.1 静态基线

LightGBM，只用 application_train：

- 类别列缺失填 Missing，转 category；
- 数值列用训练集中位数填充；
- 分层随机 + 按 SK_ID_CURR 近似 OOT 两种切分；
- 指标 AUC、KS、PR-AUC。

### 3.2 行为聚合特征

把 POS_CASH 从“客户-历史贷款-月”聚合成“客户一行”：

- DPD/DPD_DEF 的 max/mean；
- 剩余期数、分期数；
- 合同状态占比；
- 最近一个月状态、DPD 趋势；
- previous_application 的历史申请数。

### 3.3 序列模型

- 每个客户最近 18 个月的 POS_CASH 月度序列，19 个特征；
- 左侧 padding，记录 lengths；
- GRU 编码序列，和静态特征 MLP 拼接；
- BCEWithLogitsLoss，Adam，6 epochs，MPS/CPU；
- 序列标准化统计量**只用训练集**计算，避免验证集泄漏。

### 3.4 融合

LightGBM 与 GRU 的验证集预测做 rank average，避免概率尺度不一致。

## 4. 结果

| 模型 | 切分 | AUC | KS | PR-AUC |
|---|---|---:|---:|---:|
| LightGBM，仅静态 | 分层随机 | 0.7608 | 0.3931 | 0.2521 |
| LightGBM，仅静态 | 近似 OOT | 0.7608 | 0.3906 | 0.2430 |
| LightGBM，静态 + 行为聚合 | 近似 OOT | 0.7727 | 0.4163 | 0.2570 |
| GRU，静态 + 行为序列 | 近似 OOT | 0.7652 | 0.4024 | 0.2400 |
| LightGBM + GRU 排序融合 | 近似 OOT | **0.7739** | 0.4160 | 0.2564 |

关键结论：

- 表格风控里 LightGBM 仍然很强；
- GRU 单模没有超过 LightGBM；
- 融合只有小幅提升，不夸大成“深度学习显著提升”；
- 这个负结果本身也是分析能力的一部分。

## 5. 校准与分箱

在 valid 内 5:5 拆 calibration/test（近似做法）：

- raw AUC 0.7767，isotonic 0.7758；
- raw Brier 0.06590，isotonic 0.06599；
- 预测均值 0.0800，实际坏账率 0.0794，原始概率已较接近真实水平；
- 结论：不采用没有增益的 isotonic，保留原始概率。

十分位分箱：

- 坏账率从 0.88% 单调上升到 27.54%；
- top 10% lift 3.47；
- top 10% 捕获 34.68% 坏样本；
- Spearman(bin, bad_rate)=1.0。

图：

![score bins](reports/score_bins.png)

![calibration curve](reports/calibration_curve.png)

## 6. 目录

    src/
      build_behavior_features.py   聚合 POS_CASH
      build_sequences.py           构建月度序列
      train_baseline.py            LightGBM 基线
      train_sequence.py            GRU 序列模型
      blend.py                     模型融合
      calibrate.py                 校准 + 分箱
      export_serving.py            导出推理元数据
    app/main.py                    FastAPI 单条/批量评分
    data/raw/                      原始数据（不入库）
    data/processed/                聚合特征/序列
    models/                        模型与特征元数据
    reports/                       指标、图、结果表
    configs/                       配置
    scripts/                       数据检查

## 7. 运行

    cd ~/Documents/资料整理/credit_default_project
    source .venv/bin/activate
    pip install -r requirements.txt

    # 数据检查
    python scripts/inspect_data.py

    # 聚合行为特征
    python -m src.build_behavior_features

    # LightGBM 基线（静态 + 行为聚合）
    python -m src.train_baseline --split id --data data/processed/application_behavior.csv --tag behavior

    # 序列
    python -m src.build_sequences
    python -m src.train_sequence

    # 融合
    python -m src.blend

    # 校准 + 分箱
    python -m src.calibrate

    # 导出推理元数据
    python -m src.export_serving

## 8. API

启动：

    uvicorn app.main:app --reload --port 8000

文档：

    http://127.0.0.1:8000/docs

单条评分示例（只传部分字段，其余用训练集中位数/缺失填充）：

    curl -X POST http://127.0.0.1:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"features":{"EXT_SOURCE_1":0.5,"EXT_SOURCE_2":0.6,"EXT_SOURCE_3":0.4,"AMT_CREDIT":500000,"AMT_ANNUITY":25000}}'

返回：

    {"pd":0.12,"score":880,"risk_level":"medium","model":"lightgbm_behavior_id","n_features":148}

批量：

    POST /predict_batch
    {"records":[{...},{...}]}

## 9. 局限

- 数据没有真实申请日期，SK_ID_CURR 顺序只是近似 OOT，不是严格时间外推；
- 校准集来自 valid 内部拆分，严格项目应单独留 calibration set；
- 只用了 POS_CASH，未接 installments/credit_card；
- 没有做跨时间稳定性、PSI、拒绝推断；
- FastAPI 是本地 demo，不是生产服务，没有鉴权/限流/监控；
- 不包含任何公司数据或个人信息。

## 10. 下一步

- 加入 installments_payments / credit_card_balance；
- 尝试 Transformer encoder 或注意力池化；
- 做 PSI/跨时间稳定性；
- 加 SHAP/注意力解释；
- 补单元测试与 Docker。

## 11. 简历项目段

见 reports/resume_project.md。
