# 数据说明

## 来源

Kaggle: Home Credit Default Risk
https://www.kaggle.com/c/home-credit-default-risk

需要登录 Kaggle 并接受比赛规则后下载。

## 需要的文件

先下最小的三份，足够跑第一版：

- application_train.csv
- previous_application.csv
- POS_CASH_balance.csv

后续再加：

- installments_payments.csv
- credit_card_balance.csv

## 下载方式

### 方式 A：Kaggle API

1. Kaggle 头像 -> Settings -> API -> Create New Token
2. 把 kaggle.json 放到 ~/.kaggle/kaggle.json
3. 执行：

    chmod 600 ~/.kaggle/kaggle.json
    kaggle competitions download -c home-credit-default-risk -p data/raw
    cd data/raw && unzip home-credit-default-risk.zip

### 方式 B：网页手动下载

在比赛 Data 页面逐个下载，放到 data/raw/ 下。

## 约定

- 原始数据不提交 Git；
- 所有切分按时间/ID 顺序，避免随机切分造成泄漏；
- 本数据仅用于个人学习与作品集，不用于商业用途，不再分发原始数据。
