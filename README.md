# Ask-Your-Data Agent 🤖📊

An AI-powered Text-to-SQL agent that allows users to interact with databases using natural language instead of writing SQL queries manually.

## Features

- Convert natural language questions into SQL queries using Claude API.
- Generate database-aware SQL using schema context.
- Validate SQL queries using AST-based security checks.
- Enforce read-only database access.
- Apply query execution timeouts and row limits.
- Display generated SQL queries transparently.
- Automatically generate charts from query results.
- Provide an interactive analytics experience through Streamlit.

## Tech Stack

- Python
- Anthropic Claude API
- SQL
- Streamlit
- Plotly
- SQL AST Validation

## Project Structure

```text
ask-your-data/
├── agent/
├── data/
├── scripts/
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## Project Objective

To make database analytics accessible to non-technical users by transforming plain-English questions into secure SQL queries and meaningful data visualizations.

## Getting Started

1. Clone the repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Configure your Claude API key using environment variables.
4. Run the application using the appropriate Streamlit entry point.

## Project Links

- GitHub: https://github.com/akash360-coder/Ask-Your-Data-Agent