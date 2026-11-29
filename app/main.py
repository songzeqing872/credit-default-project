# -*- coding: utf-8 -*-
"""FastAPI 单条/批量评分 demo。

启动：
    uvicorn app.main:app --reload --port 8000
文档：
    http://127.0.0.1:8000/docs
"""
from pathlib import Path
import json
import math
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from lightgbm import Booster

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "models" / "feature_meta.json"
MODEL_PATH = ROOT / "models" / "baseline_lgbm_behavior_id.txt"

meta = json.loads(META_PATH.read_text(encoding="utf-8"))
booster = Booster(model_file=str(MODEL_PATH))
FEATURES = meta["feature_names"]
CATS = meta["categorical"]
MEDIAN = meta["numeric_median"]

app = FastAPI(title="Credit Default Scoring Demo", version="0.1.0")


class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    pd: float
    score: int
    risk_level: str
    model: str
    n_features: int


class BatchRequest(BaseModel):
    records: List[Dict[str, Any]]


def build_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for raw in records:
        row = {}
        for c in FEATURES:
            if c in CATS:
                v = raw.get(c)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    v = "Missing"
                v = str(v)
                if v not in CATS[c]:
                    v = "Missing"
                row[c] = v
            else:
                v = raw.get(c, MEDIAN[c])
                try:
                    v = float(v)
                    if math.isnan(v) or math.isinf(v):
                        v = MEDIAN[c]
                except Exception:
                    v = MEDIAN[c]
                row[c] = v
        rows.append(row)

    df = pd.DataFrame(rows, columns=FEATURES)
    for c in CATS:
        df[c] = pd.Categorical(df[c], categories=CATS[c])
    return df


def risk_level(p: float) -> str:
    # 仅用于 demo 的可读分档，不是生产阈值策略。
    if p < 0.03:
        return "low"
    if p < 0.10:
        return "medium"
    return "high"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": meta["model"],
        "n_features": len(FEATURES),
        "note": meta.get("note", ""),
    }


@app.get("/model")
def model_info():
    return {
        "model": meta["model"],
        "n_features": len(FEATURES),
        "target_rate": meta["target_rate"],
        "categorical": list(CATS.keys()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    df = build_frame([req.features])
    p = float(booster.predict(df)[0])
    return PredictResponse(
        pd=round(p, 6),
        score=int(round(1000 * (1 - p))),
        risk_level=risk_level(p),
        model=meta["model"],
        n_features=len(FEATURES),
    )


@app.post("/predict_batch")
def predict_batch(req: BatchRequest):
    if not req.records:
        return {"items": []}
    df = build_frame(req.records)
    probs = booster.predict(df)
    items = []
    for p in probs:
        p = float(p)
        items.append({
            "pd": round(p, 6),
            "score": int(round(1000 * (1 - p))),
            "risk_level": risk_level(p),
        })
    return {"items": items, "model": meta["model"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
