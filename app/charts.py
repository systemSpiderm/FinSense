"""Shared chart encodings for the historical dashboard."""
import altair as alt
import pandas as pd
import streamlit as st

COLORS = ["#1b6589", "#be632b", "#368577", "#785594", "#8f7047", "#697889", "#ab4865"]


def time_series(data, fields, labels, y_title, percent=False, date_title="Session", marker=None, height=238):
    frame = data[["date", *fields]].rename(columns=labels)
    names = [labels.get(k, k) for k in fields]
    long = frame.melt("date", var_name="Series", value_name="Value")
    chart = alt.Chart(long).mark_line(strokeWidth=2, point=len(frame) == 1).encode(
        x=alt.X("date:T", title=date_title),
        y=alt.Y("Value:Q", title=y_title, axis=alt.Axis(format=".0%" if percent else "~g")),
        color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=COLORS[:len(names)]),
                        legend=alt.Legend(orient="bottom", title=None, columns=2)),
        strokeDash=alt.StrokeDash("Series:N", legend=None),
        tooltip=[alt.Tooltip("date:T", title=date_title, format="%d %b %Y"), "Series:N",
                 alt.Tooltip("Value:Q", title=y_title, format=".2%" if percent else ",.3f")],
    )
    if marker is not None:
        when = alt.Chart(pd.DataFrame({"date": [marker]})).mark_rule(color="#657782", strokeDash=[3, 3]).encode(x="date:T")
        chart = chart + when
    st.altair_chart(chart.properties(height=height), use_container_width=True)


def r2_chart(full):
    cols = {"r2_mean": "Pooled", "within_ticker_r2_mean": "Within stock"}
    frame = full.assign(Year=full.fold.str[-4:]).rename(columns=cols)
    frame = frame.melt("Year", value_vars=list(cols.values()), var_name="Score", value_name="R²")
    bars = alt.Chart(frame).mark_bar().encode(
        x=alt.X("Year:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Score:N", y=alt.Y("R²:Q", title="Mean test R²", scale=alt.Scale(zero=True)),
        color=alt.Color("Score:N", scale=alt.Scale(domain=list(cols.values()), range=COLORS[:2]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Year", "Score", alt.Tooltip("R²:Q", format=".3f")],
    )
    zero = alt.Chart(pd.DataFrame({"value": [0]})).mark_rule(color="#57646a").encode(y="value:Q")
    st.altair_chart((bars + zero).properties(height=210), use_container_width=True)
