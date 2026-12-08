"""Build Plotly charts from query result dataframes."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.api.types import is_numeric_dtype


def make_chart(df: pd.DataFrame, chart_type: str) -> go.Figure | None:
    """Create a chart from the result's x and y columns when applicable."""
    if df.empty or len(df.columns) < 2 or chart_type == "table":
        return None

    numeric_columns = [
        column for column in df.columns if is_numeric_dtype(df[column].dtype)
    ]
    if chart_type == "scatter":
        if len(numeric_columns) < 2:
            return None
        return px.scatter(
            df,
            x=numeric_columns[0],
            y=numeric_columns[-1],
        )
    if chart_type not in {"bar", "line", "pie"} or not numeric_columns:
        return None

    y_column = numeric_columns[-1]
    x_column = next((column for column in df.columns if column != y_column), None)
    if x_column is None:
        return None
    if chart_type == "pie":
        if len(df) > 6:
            return None
        return px.pie(df, names=x_column, values=y_column)
    if chart_type == "line":
        return px.line(df.sort_values(by=x_column), x=x_column, y=y_column)

    return px.bar(df.head(40), x=x_column, y=y_column)
