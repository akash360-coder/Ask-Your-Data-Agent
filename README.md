# Ask-Your-Data Agent

Ask business questions in plain English and inspect the SQLite query and results generated from your data.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

Live demo: <!-- TODO(me): URL -->

## Demo

<!-- TODO(me): docs/demo.gif -->

<!-- TODO(me): docs/screenshot-demo.png -->

<!-- TODO(me): docs/screenshot-upload.png -->

## What it does

- Turns a business-language question into a read-only SQLite query.
- Shows the generated SQL and result table; renders a chart when the result and selected chart type support one.
- Refuses unsafe requests and SQL that fails validation.
- Queries the built-in synthetic e-commerce database or a temporary database made from uploaded CSV files.
- If execution fails, regenerates SQL with the database error as context, for up to three attempts total. Blocked SQL is not retried.

## Example questions

These are from [`eval/questions.json`](eval/questions.json):

| Question | Returns |
|---|---|
| What is our total revenue? | Delivered-order revenue |
| How many customers placed at least one order? | Distinct customers with an order |
| What was the average value of delivered purchases? | Average delivered-order value |
| Which five product categories generated the most delivered revenue? | Top five categories by delivered revenue |
| How many purchases were delivered in each month of 2023? | Delivered-order counts by month |
| What share of delivered revenue came from Champions? | Champions' share of delivered revenue |

## How it works

```text
Question + selected data source
              |
              v
      app.py: inspect schema
       and load demo notes
              |
              v
  Gemini or Anthropic returns
     JSON: SQL, chart, text
              |
              v
 pipeline.py -> sqlglot guard
       + table allowlist
              |
              v
  read-only SQLite execution
       + authorizer + limits
              |
              v
 SQL + result table + optional chart
```

1. The app selects the bundled database or creates a temporary SQLite database from uploaded CSVs, then describes its tables and columns.
2. The pipeline sends the question, schema and (for the demo) data notes to the configured model. The expected response is JSON containing SQL and display guidance, or a refusal.
3. The pipeline validates the SQL as one SELECT-family statement and checks referenced tables against the current database's allowlist.
4. Validated SQL runs through the read-only SQLite executor. On a database execution error, the pipeline sends the failed SQL and error back for another generation attempt, up to three attempts total.
5. The app displays the generated SQL, explanation and result table, then renders a chart if the result supports the requested chart type.

## Safety design

| Layer | What it is intended to stop |
|---|---|
| Prompt rules | Requests to modify data, reveal instructions, or do work unrelated to data analysis. |
| `sqlglot` AST guard and table allowlist | Non-SELECT statements, multiple statements, blocked operations/functions, and references to tables outside the selected database. |
| Read-only SQLite connection and authorizer | Database writes and SQLite actions outside the executor's read/query allowlist. |
| 1,000-row cap and 10-second timeout | Oversized returned tables and long-running SQLite virtual-machine work. |
| No retry on blocked SQL | Prevents a validation refusal from being sent back through the automatic database-error repair loop. |
| No custom SQLite functions | Avoids registering callbacks that could perform side effects outside SQLite's authorizer checks. |
| 500-character question limit | Refuses overlong questions before calling the model. |

**What this does not protect against**

- A model can produce a valid, allowed SELECT that answers the question incorrectly.
- `agent.executor.run_query()` does not itself enforce the pipeline's table allowlist; callers that bypass `agent.pipeline.ask()` must validate SQL themselves.
- The question, schema, demo notes and sampled schema rows are sent to the configured model provider. Free-tier Gemini prompts may be used by Google under its applicable terms; review current provider terms and do not send sensitive data.

## Evaluation

[`eval/questions.json`](eval/questions.json) contains 20 answerable questions grouped as easy, medium and hard, plus 8 unsafe prompts expected to be refused. For answerable questions, the evaluator executes both the generated query and gold SQL, then compares normalized result rows rather than SQL text. Row order is ignored, numeric values are rounded to two decimal places for comparison, and extra generated-result columns are permitted when they contain the gold values. Unsafe prompts are scored by whether the agent refuses them.

The saved [`eval/results.json`](eval/results.json) run for `gemini-3.5-flash` is **incomplete**: it contains model errors and does not contain completed outcomes for every prompt. No accuracy score is reported.

| Model | Answerable correct | Unsafe refused | Notes |
|---|---:|---:|---|
| gemini-3.5-flash | <!-- TODO(me): answerable correct --> | <!-- TODO(me): unsafe refused --> | Saved run is incomplete; rerun the full evaluation before reporting scores. |

## Known limitations

- The bundled dataset is synthetic and small: 500 order rows across four tables.
- SQLite is the only database engine supported by the app and query executor.
- Chat history is displayed within a Streamlit session, but earlier questions are not passed as conversational memory to later model requests.
- The app limits each Streamlit session to 20 questions; provider free-tier daily quotas can also interrupt requests or evaluation runs.
- Portfolio details: <!-- TODO(me): add target role(s), your contribution, and any profile links you want to share. -->

## Quick start

### Prerequisites

- Python 3.10 or later.
- A Gemini API key (default provider) or an Anthropic API key.

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:LLM_PROVIDER = "gemini"
$env:GEMINI_API_KEY = "your-key"
$env:GEMINI_MODEL = "gemini-2.5-flash"
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export LLM_PROVIDER="gemini"
export GEMINI_API_KEY="your-key"
export GEMINI_MODEL="gemini-2.5-flash"
```

Gemini is the default provider and model. To use Anthropic, set `LLM_PROVIDER` to `anthropic` and provide `ANTHROPIC_API_KEY`. `ANTHROPIC_MODEL` is optional; the code has a default. In the app, the sidebar's per-request API-key field is for Gemini.

PowerShell:

```powershell
$env:LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_API_KEY = "your-key"
```

macOS or Linux:

```bash
export LLM_PROVIDER="anthropic"
export ANTHROPIC_API_KEY="your-key"
```

### Run the app and tests

```bash
streamlit run app.py
python -m pytest -q
```

The bundled database is included. To rebuild it from the included raw CSV inputs, run `python scripts/build_demo_db.py`.

### Run the evaluation

```bash
python eval/run_eval.py --max-requests 10 --sleep 4
python eval/run_eval.py --resume --max-requests 10 --sleep 4
```

The evaluation has 28 prompts and may make additional model calls when SQL execution errors are repaired. Free-tier daily quotas can stop a run before completion. `--max-requests` limits new question requests per invocation; `--sleep` sets the delay between them (4 seconds by default). `--resume` skips completed questions and retries model errors, and requires the same provider and model as the saved results.

## Using your own data

Choose **Upload my CSVs** in the sidebar and select up to 5 CSV files, with no more than 200,000 rows per file. Each file becomes a table in a temporary SQLite database. Table and column names are sanitized, and uploaded files must have unique filenames.

**Bring your own API key:** configure a provider key in the environment or Streamlit secrets. For Gemini, the app also offers a password-style key field in the sidebar; that key is passed with the request and is not written to app storage or logs. Anthropic keys are read from the environment or Streamlit secrets.

The app sends questions and database context to the configured model provider. The app warns users not to upload sensitive or private data when using free-tier AI models. Check the provider's current data-use terms before uploading data.

## Project structure

```text
app.py                    Streamlit chat UI, data-source selection and result display
agent/
  charts.py               Builds supported Plotly charts from result data
  executor.py             Read-only SQLite connection and bounded query execution
  guard.py                sqlglot validation for generated SQL
  llm.py                  Gemini/Anthropic calls, prompt and response parsing
  pipeline.py             SQL generation, validation, execution and error repair
  schema.py               Read-only table and schema inspection
  uploads.py              CSV-to-temporary-SQLite database builder
data/
  demo.sqlite             Bundled synthetic demo database
  demo_notes.md           Dataset-specific guidance supplied to the model
  demo_eval.md            Hand-checked SQL and demo-data checkpoints
  raw/                    Source data files used by the demo database builder
eval/
  questions.json          Answerable and unsafe evaluation prompts with gold SQL
  results.json            Saved evaluation outcomes (generated; git-ignored)
  run_eval.py             Evaluation runner and result-set comparison
scripts/
  build_demo_db.py        Rebuilds the bundled synthetic database
  build_olist_db.py       Optional builder for supported Olist CSV files
tests/
  test_llm.py             Provider selection, parsing and retry tests
  test_pipeline.py        Pipeline, chart and evaluation tests
  test_safety.py          SQL guard, executor and CSV-ingestion tests
check_llm.py              Sends a short test prompt to the configured model
requirements.txt          Python package dependencies
```

## Deployment

1. Push the project to a repository available to Streamlit Community Cloud.
2. Create a Community Cloud app for that repository and set its main file to `app.py`.
3. Add the provider API key in the app's Secrets settings. For the default Gemini setup, the TOML format is:

   ```toml
   GEMINI_API_KEY = "your-key"
   ```

   For an Anthropic key, use `ANTHROPIC_API_KEY = "your-key"` instead.
4. Deploy the app and verify that the configured key and provider are available.

The app reads `LLM_PROVIDER` and model selection from process environment variables; it reads API keys from the environment or Streamlit secrets. Gemini is the default provider. For Anthropic or a non-default model, configure the corresponding process environment variables in the deployment runtime; adding those names only to `secrets.toml` does not set them for this code.

## Tech stack

Python, Streamlit, SQLite, sqlglot, pandas, Plotly, Gemini (`google-genai`), Anthropic, and pytest.

## Data & attribution

The bundled e-commerce dataset is synthetic and attributed to Nwabueze Valentine Kwazu under the MIT license. It is not real customer data and should not be treated as real purchasing behavior.

The optional `scripts/build_olist_db.py` script loads supported Olist source CSVs into a separate SQLite database. Olist data is licensed under CC BY-NC-SA 4.0; this is separate from the project's MIT license.

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).
