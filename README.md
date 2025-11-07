# AskDB

AskDB is a Natural Language to SQL system that lets users ask questions about their data and get answers powered by LLMs. It:

- Converts natural language questions into SQL queries.
- Executes queries against SQLite databases (and CSVs converted to SQLite).
- Generates natural-language summaries of results.

## Project Structure

AskDB/
- backend/
  - app/
- colab/
- data/
- frontend/
- models/
- docs/

## Quickstart (Windows, PowerShell)

1) Create virtual environment and install deps

```
py -3 -m venv .venv
.\.venv\Scripts\python -m pip install -U pip setuptools wheel
.\.venv\Scripts\python -m pip install -r requirements.txt
```

2) Run the (placeholder) FastAPI app during early development

```
uvicorn app.main:app --reload --app-dir backend
```

Note: The backend app will be expanded in later steps.

## Notes
- SQLite comes bundled with Python as `sqlite3`; you do not need to install `sqlite3` from pip.
- Model training happens in notebooks under `colab/`.
- Data samples/previews go under `data/`.
