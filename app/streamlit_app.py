"""Start with python -m streamlit run app/streamlit_app.py."""
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import views
from app.archive import archive_dir, catalog

st.set_page_config(page_title="FinSense-Vol · Historical study", layout="wide")


def main():
    directory = archive_dir()
    demo, runs, default = catalog(directory)
    st.sidebar.title("FinSense-Vol")
    st.sidebar.caption("FinTech & Artificial Intelligence")
    page = st.sidebar.radio("Explore", ["Overview", "Market & sentiment", "Forecasts", "Evaluation",
                                         "Ablations", "Portfolio", "Model diagnostics"])
    if page in {"Forecasts", "Evaluation", "Portfolio", "Model diagnostics"}:
        folds = sorted({r.fold for r in runs.values()})
        fold = views.pick("Test period", folds, default[0], {f: f[-4:] for f in folds})
    if page in {"Forecasts", "Portfolio", "Model diagnostics"}:
        run = views.run_select(runs, fold, default)
    st.sidebar.divider()
    source = "Corrected review_v2 archive" if demo["format_version"] == 2 else "Completed version-3 study"
    st.sidebar.caption(f"Historical research demo · {source}. All outcomes shown were observed retrospectively.")
    if page == "Overview":
        views.overview(directory, demo, runs)
    elif page == "Market & sentiment":
        views.market()
    elif page == "Forecasts":
        views.forecasts(directory, demo, run)
    elif page == "Evaluation":
        views.evaluation(directory, demo, fold)
    elif page == "Ablations":
        views.ablations(directory, demo)
    elif page == "Portfolio":
        views.portfolio(directory, demo, run)
    else:
        views.diagnostics(directory, demo, run)


try:
    main()
except (OSError, KeyError, ValueError) as error:
    st.error(f"Historical data unavailable. Check the selected archive and its manifests. {error}")
