import os
import sqlite3
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import pandas as pd

app = FastAPI(title="AskDB Backend")


@app.get("/health")
def health():
    return {"status": "ok"}


# Lazy load models using env variables
_nl2sql_tokenizer = None
_nl2sql_model = None
_summarizer = None


def get_nl2sql_models():
    global _nl2sql_tokenizer, _nl2sql_model
    model_name = os.getenv("ASKDB_NL2SQL_MODEL")
    if not model_name:
        raise HTTPException(status_code=503, detail="NL2SQL model not configured. Set ASKDB_NL2SQL_MODEL to your HF model ID.")
    if _nl2sql_model is None or _nl2sql_tokenizer is None:
        _nl2sql_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _nl2sql_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return _nl2sql_tokenizer, _nl2sql_model


def get_summarizer():
    global _summarizer
    model_name = os.getenv("ASKDB_SUMMARIZER_MODEL")
    if not model_name:
        raise HTTPException(status_code=503, detail="Summarizer model not configured. Set ASKDB_SUMMARIZER_MODEL to your HF model ID.")
    if _summarizer is None:
        _summarizer = pipeline("text2text-generation", model=model_name)
    return _summarizer


class NLQuery(BaseModel):
    nl_query: str
    schema: str
    db_path: Optional[str] = None


@app.post("/generate-sql/")
def generate_sql(req: NLQuery):
    tokenizer, model = get_nl2sql_models()
    prompt = f"Schema: {req.schema}\nQuestion: {req.nl_query}\nSQL:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=128)
    sql = tokenizer.decode(outputs[0], skip_special_tokens=True)

    result: Dict[str, Any] = {"nl_query": req.nl_query, "sql": sql}
    if req.db_path:
        rows = execute_query(sql, req.db_path)
        result["rows"] = rows
    return result


def execute_query(sql: str, db_path: str) -> List[Dict[str, Any]]:
    if not sql.strip().lower().startswith("select"):
        raise HTTPException(status_code=400, detail="Only SELECT queries are allowed.")
    if not os.path.exists(db_path):
        raise HTTPException(status_code=404, detail=f"Database not found: {db_path}")
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in result]
    finally:
        conn.close()


UPLOAD_DIR = os.path.abspath(os.getenv("ASKDB_UPLOAD_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "user_dbs")))
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/upload-db/")
async def upload_db(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())

    if file.filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
        db_path = os.path.join(UPLOAD_DIR, "converted.db")
        conn = sqlite3.connect(db_path)
        try:
            df.to_sql("uploaded_table", conn, index=False, if_exists="replace")
        finally:
            conn.close()
        return {"message": "CSV converted", "db_path": db_path, "tables": ["uploaded_table"]}

    return {"message": "DB uploaded", "db_path": file_path}


class SummarizePayload(BaseModel):
    table_text: str


@app.post("/summarize-results/")
def summarize_results(data: SummarizePayload):
    summarizer = get_summarizer()
    summary = summarizer(data.table_text, max_length=100)[0]["generated_text"]
    return {"summary": summary}
