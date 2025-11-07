from fastapi import FastAPI

app = FastAPI(title="AskDB Backend")


@app.get("/health")
def health():
    return {"status": "ok"}
