from fastapi import FastAPI
from api.schemas import QueryRequest, QueryResponse
from runtime.summary import load_latest_summary
from rag.cli import run_query

app = FastAPI(title="RAG Capstone API", version="v1")


@app.get("/health")
def health():
    return {"status": "ok", "version": "capstone-v1"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    decision = run_query(
        query=req.query,
        top_k=req.top_k,
    )
    return QueryResponse(**decision)


@app.get("/eval/summary")
def eval_summary():
    return load_latest_summary()
