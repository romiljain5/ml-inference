from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ml-inference", version="1.0.0")

_embedding_cache: dict[str, list[float]] = {}


class PredictRequest(BaseModel):
    transaction_id: str
    features: list[float]


@app.get("/health")
def health():
    return {"status": "ok", "service": "ml-inference"}


@app.post("/v1/predict")
def predict(body: PredictRequest):
    score = sum(body.features) / max(len(body.features), 1)
    return {"transactionId": body.transaction_id, "riskScore": round(score, 4)}


@app.post("/v1/embeddings/cache")
def cache_embedding(key: str, vector: list[float]):
    _embedding_cache[key] = vector
    return {"cached": True, "keys": len(_embedding_cache)}
