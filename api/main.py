from fastapi import FastAPI
from api.schemas import QueryRequest, QueryResponse
from runtime.trace import write_trace
from runtime.summary import load_latest_summary

# IMPORTANT: import your existing runner
from rag.cli import run_query   # ← adjust if name differs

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

    trace_id = write_trace(decision)

    return {
        "trace_id": trace_id,
        **decision,
    }


@app.get("/eval/summary")
def eval_summary():
    return load_latest_summary()
