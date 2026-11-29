# 模型结果

数据：Home Credit Default Risk，application_train + POS_CASH_balance。

| 模型 | 切分 | AUC | KS | PR-AUC |
|---|---|---:|---:|---:|
| LightGBM，仅静态特征 | 分层随机 | 0.7608 | 0.3931 | 0.2521 |
| LightGBM，仅静态特征 | 按 SK_ID_CURR 近似 OOT | 0.7608 | 0.3906 | 0.2430 |
| LightGBM，静态 + POS_CASH 聚合 | 按 SK_ID_CURR 近似 OOT | 0.7727 | 0.4163 | 0.2570 |
| GRU，静态 + POS_CASH 序列 | 按 SK_ID_CURR 近似 OOT | 0.7652 | 0.4024 | 0.2400 |
| LightGBM + GRU 排序融合 | 按 SK_ID_CURR 近似 OOT | **0.7739** | 0.4160 | 0.2564 |

说明：

- 目标坏样本率约 8.07%；
- 数据没有真实申请日期，SK_ID_CURR 顺序只是近似时间外推；
- GRU 单模没有超过 LightGBM，说明表格任务中 GBDT 仍然很强；
- 融合有小幅提升，但不要夸大；面试重点讲“为什么序列模型没有赢”；
- 下一步：概率校准、分数分箱、FastAPI、README。

## 校准与分箱

在 valid 内再按 5:5 分层拆成 calibration/test（近似做法，严格项目应单独留校准集）：

- raw AUC 0.7767，isotonic 后 0.7758；
- raw Brier 0.06590，isotonic 后 0.06599；
- 预测均值 0.0800，实际坏账率 0.0794，概率已比较接近真实水平；
- 结论：isotonic 没有带来提升，保留原始概率，记录“已做校准但没有盲目采用”。

十分位分箱：

- 坏账率从最低档 0.88% 单调上升到最高档 27.54%；
- top 10% 坏账率 27.54%，lift 3.47；
- top 10% 捕获约 34.68% 的坏样本；
- Spearman(bin, bad_rate)=1.0。

图：reports/score_bins.png、reports/calibration_curve.png。

下一步：FastAPI、README、简历项目段。
