"""Local browser dashboard for exported CityFlow results."""

import csv
import os
from pathlib import Path

import streamlit as st

from cityflow.scenario import read_json
from cityflow.visualization import LABELS, benchmark_figure, control_figure, load_replay, map_figure, traffic_figure

st.set_page_config(page_title="CityFlow", layout="wide")
st.title("CityFlow")
output = Path(st.sidebar.text_input("Results directory", os.getenv("CITYFLOW_RESULTS", "outputs/local")))
if not (output / "traffic/summary.csv").is_file():
    st.info("Choose the directory containing the exported traffic/ and benchmarks/ folders.")
    st.stop()


def csv_rows(path):
    fields = {"completed", "mean_wait_s_per_released", "mean_completed_travel_s", "mean_stopped_on_roads",
              "workload", "workers", "speedup", "median_ms", "throughput_per_s"}
    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: (float(value) if value else None) if key in fields else value
                 for key, value in row.items()} for row in csv.DictReader(stream)]


tab, outcomes, performance = st.tabs(["Traffic replay", "Traffic outcomes", "Performance"])
with tab:
    left, right = st.columns(2)
    scenario = left.selectbox("Scenario", ["closure", "normal", "peak"], format_func=str.title)
    strategy = right.selectbox("Strategy", list(LABELS), index=2, format_func=LABELS.get)
    network, data = load_replay(output, scenario, strategy)
    metrics = st.columns(3)
    metrics[0].metric("Completed trips", data["summary"]["completed"])
    metrics[1].metric("Mean wait per released vehicle", f'{data["summary"]["mean_wait_s_per_released"]} s')
    metrics[2].metric("Reroute decisions", data["summary"]["reroutes"])
    st.plotly_chart(map_figure(network, data), use_container_width=True)
    st.plotly_chart(control_figure(network, data), use_container_width=True)
    with st.expander("Signal plans and route decisions"):
        st.dataframe(data["signals"])
        st.dataframe(data["routes"])
with outcomes:
    summaries = csv_rows(output / "traffic/summary.csv")
    st.plotly_chart(traffic_figure(summaries), use_container_width=True)
    st.dataframe(summaries)
with performance:
    path = output / "benchmarks/benchmark_summary.csv"
    if path.is_file():
        rows = csv_rows(path)
        selected = st.selectbox("Performance metric", ["speedup", "median_ms", "throughput_per_s"])
        st.plotly_chart(benchmark_figure(rows, selected), use_container_width=True)
        st.dataframe(rows)
    else:
        st.info("This export has no benchmark results.")
    if (output / "correctness.json").is_file():
        st.dataframe(read_json(output / "correctness.json"))
