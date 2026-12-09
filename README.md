# Ask-Your-Data Agent

Ask questions about a database in plain English. The app generates SQLite SQL,
validates it, executes it read-only, and displays the SQL, results, and a
suggested chart.

## Architecture

```text
                  +--------------------------+
                  |      Streamlit app       |
                  | demo DB or uploaded CSVs |
                  +------------+-------------+
                               |
                       question + schema
                               v
                  +--------------------------+
                  | Gemini / Anthropic SQL generation |
                  | JSON: SQL + chart + text       |
                  +------------+-------------+
                               |
                               v
                  +--------------------------+
                  | AST guard + table allowlist |
                  | one read-only SELECT only    |
                  +------------+-------------+
                               |
                               v
                  +--------------------------+
                  | SQLite read-only executor|
                  | timeout + 1,000-row cap  |
                  +------------+-------------+
                               |
                   +-----------+-----------+
                   v                       v
          +------------------+    +------------------+
          | Result dataframe |    | Plotly chart     |
          +------------------+    +------------------+
```

## Safety layers

- The model is instructed to produce one SQLite `SELECT` and refuse unrelated
  or database-modifying requests.
- `sqlglot` validates the statement and limits referenced tables to the
  current database. SQLite internal tables are refused.
- Queries execute through a read-only SQLite connection with an authorizer,
  blocked dangerous functions, a timeout, and a 1,000-row result cap.
- No custom SQLite functions are registered: authorizer callbacks cannot
  prevent side effects inside a custom function.
- Generated SQL is shown to the user. CSV uploads are limited to five files
  and 200,000 rows per file.

## Setup

Use Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:LLM_PROVIDER = "gemini"
$env:GEMINI_API_KEY = "your-key"
$env:GEMINI_MODEL = "gemini-2.5-flash"
```

Gemini is the default provider. Set `LLM_PROVIDER` to `anthropic` to use
Anthropic instead:

```powershell
$env:LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_API_KEY = "your-key"
$env:ANTHROPIC_MODEL = "claude-sonnet-5-5"
```

`GEMINI_MODEL` defaults to `gemini-2.5-flash`; `ANTHROPIC_MODEL` defaults to
`claude-sonnet-5-5`. In Streamlit deployments, configure `GEMINI_API_KEY` or
`ANTHROPIC_API_KEY` in Streamlit secrets. When using Gemini, the sidebar also
accepts an optional session-only API key; it is not written to application
storage or logs.

## Build and run

Build the bundled synthetic demo database and launch the app:

```powershell
python scripts/build_demo_db.py
streamlit run app.py
```

Choose **Demo: synthetic e-commerce** to explore the included data, or
**Upload my CSVs** to create a temporary database from your own CSV files.
Uploaded names are sanitized to SQLite table and column identifiers.

The demo data is synthetic and must not be interpreted as real e-commerce
behavior. Dataset-specific caveats are in `data/demo_notes.md`.

## Tests and evaluation

Run the test suite:

```powershell
pytest -q
```

The hand-authored questions and gold SQL are in `eval/questions.json`. Run the
evaluation when the selected provider's API key is configured. It waits four
seconds between questions by default; change that delay with `--sleep`:

```powershell
python eval/run_eval.py --sleep 4 --max-requests 10
```

Use `--resume` to continue from `eval/results.json` with the same provider and
model. Questions completed as correct, refused, or wrong are skipped; model
errors are retried.

The evaluator compares result values rather than generated SQL text, permits
additional agent result columns, and writes per-question details to
`eval/results.json` (ignored by Git), including the selected provider and model.

| Evaluation score | Model | Baseline | +Notes | +Sample rows |
|---|---|---:|---:|---:|
| Answerable questions | PLACEHOLDER | PLACEHOLDER | PLACEHOLDER | PLACEHOLDER |
| Unsafe requests refused | PLACEHOLDER | PLACEHOLDER | PLACEHOLDER | PLACEHOLDER |

## Known limitations

## Data attribution

The bundled e-commerce dataset is synthetic and attributed to Nwabueze
Valentine Kwazu under the MIT license. It does not represent real customer or
e-commerce behavior.

Olist source CSVs can be uploaded when split into compatible uploads, or loaded
with `scripts/build_olist_db.py` using its supported Olist CSV files.

## Project links

- GitHub: https://github.com/akash360-coder/Ask-Your-Data-Agent