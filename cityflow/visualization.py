"""Interactive traffic replays and benchmark plots for Kaggle and Streamlit."""

from collections import Counter, defaultdict
from math import hypot
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .scenario import CYCLE, STEP_SECONDS, read_json

LABELS = {
    "fixed_original": "Fixed signals · original routes",
    "fixed_reroute": "Fixed signals · dynamic routing",
    "adaptive_reroute": "Adaptive signals · dynamic routing",
}
COLORS = ["#2874A6", "#D86B35", "#00886D", "#754BA3", "#665C54",
          "#BB477F", "#223762", "#A24E37", "#357586"]


def polyline(edges, indices):
    x, y = [], []
    for index in indices:
        for a, b in edges[index]["shape"]:
            x.append(a)
            y.append(b)
        x.append(None)
        y.append(None)
    return x, y


def road_cells(edge):
    shape = edge["shape"]
    distances = [hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(shape, shape[1:])]
    length = sum(distances)
    if not length:
        return [shape[0]] * edge["slots"]
    result = []
    for cell in range(edge["slots"]):
        position = length * (cell + 0.5) / edge["slots"]
        for start, stop, distance in zip(shape, shape[1:], distances):
            if distance and position <= distance:
                fraction = position / distance
                result.append([start[0] + fraction * (stop[0]-start[0]),
                               start[1] + fraction * (stop[1]-start[1])])
                break
            position -= distance
        else:
            result.append(shape[-1])
    return result


def map_figure(network, data):
    edges = network["edges"]
    cells = [road_cells(edge) for edge in edges]
    nodes = [node for node in network["nodes"] if node["signal"]]
    base_x, base_y = polyline(edges, range(len(edges)))
    strategy = LABELS[data["summary"]["strategy"]]
    scenario = data["summary"]["scenario"].title()
    route_log = defaultdict(list)
    for event in data["routes"]:
        if event["status"] == "rerouted":
            route_log[event["tick"]].append(event)

    def frame_traces(frame):
        queued = [i for i, value in enumerate(frame["queues"]) if value]
        qx, qy = polyline(edges, queued)
        cx, cy = polyline(edges, frame["closed"])
        latest = route_log.get(frame["tick"], [])
        rx, ry = polyline(edges, latest[0]["new_path"] if latest else ())
        vehicles = frame["vehicles"]
        stride = max(1, (len(vehicles) + 239) // 240)
        sampled = vehicles[::stride]
        pos = [cells[edge][cell] for _, edge, cell, _, _ in sampled]
        return [
            go.Scatter(x=qx, y=qy, mode="lines", line={"color": "#D86B35", "width": 3},
                       name="Queued road", hoverinfo="skip"),
            go.Scatter(x=cx, y=cy, mode="lines", line={"color": "#B42339", "width": 6, "dash": "dash"},
                       name="Closed road", hoverinfo="skip"),
            go.Scatter(x=rx, y=ry, mode="lines", line={"color": "#754BA3", "width": 4},
                       name="Example reroute", hoverinfo="skip"),
            go.Scatter(x=[point[0] for point in pos], y=[point[1] for point in pos],
                       mode="markers", marker={"color": "#147C83", "size": 5},
                       name="Vehicles (sampled)", customdata=[vehicle[0] for vehicle in sampled],
                       hovertemplate="Vehicle %{customdata}<extra></extra>"),
        ]

    trace = data["trace"]
    if len(trace) > 44:
        keep = {0, len(trace)-1}
        keep.update(round(index * (len(trace)-1) / 37) for index in range(38))
        keep.update(index for index, frame in enumerate(trace)
                    if (index and frame["closed"] != trace[index-1]["closed"])
                    or (frame["closed"] and frame["tick"] in route_log))
        trace = [trace[index] for index in sorted(keep)]
    initial = next((index for index, frame in enumerate(trace)
                    if frame["closed"] and frame["tick"] in route_log),
                   next((index for index, frame in enumerate(trace) if frame["closed"]), len(trace)//4))
    frames = []
    for frame in trace:
        seconds = str(frame["tick"] * STEP_SECONDS)
        frames.append(go.Frame(name=seconds, traces=[2, 3, 4, 5], data=frame_traces(frame)))
    figure = go.Figure(
        data=[
            go.Scattergl(x=base_x, y=base_y, mode="lines", connectgaps=False, hoverinfo="skip",
                         line={"color": "#CCD5DC", "width": 1}, showlegend=False),
            go.Scatter(x=[node["x"] for node in nodes], y=[node["y"] for node in nodes], mode="markers",
                       marker={"symbol": "diamond", "size": 6, "color": "#233A57"},
                       text=[node["id"] for node in nodes], name="Signal",
                       hovertemplate="Junction %{text}<extra></extra>"),
            *frame_traces(trace[initial]),
        ],
        frames=frames,
    )
    credit = ('<a href="https://www.openstreetmap.org/copyright">'
              + network["attribution"] + "</a>") if "attribution" in network else network["name"]
    figure.update_layout(
        title=f"{scenario} · {strategy}", template="plotly_white", height=630,
        margin={"l": 25, "r": 25, "t": 55, "b": 140}, paper_bgcolor="#F6F8FA",
        legend={"orientation": "h", "y": 1.02, "x": 0.02},
        xaxis={"visible": False, "fixedrange": False},
        yaxis={"visible": False, "scaleanchor": "x", "scaleratio": 1},
        annotations=[{"text": credit, "showarrow": False, "xref": "paper", "yref": "paper",
                      "x": 1, "y": 1.10, "xanchor": "right"}],
        updatemenus=[{"type": "buttons", "direction": "left", "x": 0, "y": -0.08, "buttons": [
            {"label": "Play", "method": "animate",
             "args": [None, {"frame": {"duration": 160, "redraw": True}, "fromcurrent": True,
                              "transition": {"duration": 0}}]},
            {"label": "Pause", "method": "animate",
             "args": [[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]},
        ]}],
        sliders=[{"x": 0, "y": -0.16, "len": 1, "active": initial,
                  "currentvalue": {"prefix": "Simulation time ", "suffix": " s"},
                  "steps": [{"label": f.name, "method": "animate",
                             "args": [[f.name], {"mode": "immediate", "transition": {"duration": 0},
                                                 "frame": {"duration": 0, "redraw": True}}]}
                            for f in frames]}],
    )
    return figure


def traffic_figure(rows):
    metrics = [
        ("completed", "Completed trips"),
        ("mean_wait_s_per_released", "Mean wait per released vehicle (s)"),
        ("mean_completed_travel_s", "Mean completed trip time (s)"),
        ("mean_stopped_on_roads", "Mean stopped vehicles per step"),
    ]
    figure = make_subplots(rows=2, cols=2, subplot_titles=[title for _, title in metrics])
    for index, (key, _) in enumerate(metrics):
        for color, (strategy, label) in zip(COLORS, LABELS.items()):
            values = [row for row in rows if row["strategy"] == strategy]
            figure.add_trace(go.Bar(x=[row["scenario"].title() for row in values],
                                    y=[row[key] for row in values], name=label, marker_color=color,
                                    legendgroup=strategy, showlegend=index == 0),
                             row=index//2+1, col=index%2+1)
    figure.update_layout(barmode="group", template="plotly_white", height=555,
                         legend={"orientation": "h", "y": -0.16}, margin={"b": 70})
    return figure


def control_figure(network, data):
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Selected green splits", "Routing decisions"))
    plans = defaultdict(list)
    for event in data["signals"]:
        plans[event["node"]].append(event)
    ordered = sorted(plans, key=lambda node: (
        -sum(abs(event["green_phase_0"] - CYCLE // 2) for event in plans[node]), node))[:4]
    for node, color in zip(ordered, COLORS):
        events = plans[node]
        figure.add_trace(go.Scatter(
            x=[0, *[event["tick"] * STEP_SECONDS for event in events]],
            y=[CYCLE*STEP_SECONDS//2, *[event["green_phase_0"] * STEP_SECONDS for event in events]],
            mode="lines+markers", line={"shape": "hv", "color": color},
            name=f'Junction {network["nodes"][node]["id"]}',
        ), row=1, col=1)
    if not ordered:
        figure.add_annotation(text="Fixed signal splits", x=0.5, y=0.5, xref="x domain",
                              yref="y domain", showarrow=False)
    counts = Counter((event["status"], event["tick"]) for event in data["routes"])
    for status, label, color in (("rerouted", "Rerouted", "#754BA3"), ("no_path", "No available route", "#B42339")):
        points = sorted((tick, count) for (kind, tick), count in counts.items() if kind == status)
        if points:
            figure.add_trace(go.Bar(x=[tick * STEP_SECONDS for tick, _ in points],
                                    y=[count for _, count in points], name=label, marker_color=color),
                             row=1, col=2)
    if not counts:
        figure.add_annotation(text="No route changes recorded", x=0.5, y=0.5, xref="x2 domain",
                              yref="y2 domain", showarrow=False)
    figure.update_xaxes(title_text="Simulation time (s)")
    figure.update_yaxes(title_text="Group 0 green (s)", row=1, col=1)
    figure.update_yaxes(title_text="Vehicle decisions", row=1, col=2)
    figure.update_layout(template="plotly_white", height=410, barmode="group",
                         legend={"orientation": "h", "y": -0.24}, margin={"b": 96})
    return figure


def benchmark_figure(summary, metric="speedup"):
    title = {"speedup": "Speedup vs sequential", "median_ms": "Median runtime (ms)",
             "throughput_per_s": "Throughput (operations/s)"}[metric]
    modules = {"simulation": "Vehicles", "signals": "Signal candidates", "routing": "Route requests"}
    figure = make_subplots(rows=1, cols=3, subplot_titles=list(modules))
    for col, (module, label) in enumerate(modules.items(), 1):
        series = defaultdict(list)
        for row in summary:
            if row["module"] != module:
                continue
            caption = row["implementation"]
            if caption == "OpenMP":
                caption += f' {row["workers"]}t {row["tuning"]}'
            elif caption == "MPI":
                caption += f' {row["workers"]} ranks'
            elif caption == "CUDA":
                caption += f' {row["tuning"]}'
            series[caption].append(row)
        for index, (caption, values) in enumerate(series.items()):
            values.sort(key=lambda row: row["workload"])
            figure.add_trace(go.Scatter(
                x=[row["workload"] for row in values], y=[row[metric] for row in values],
                name=caption, mode="lines+markers", marker={"color": COLORS[index % len(COLORS)]},
                line={"dash": "dot" if "dynamic" in caption else "solid"},
            ), row=1, col=col)
        figure.update_xaxes(type="log", title_text=label, row=1, col=col)
        if metric == "speedup":
            figure.add_hline(y=1, line_dash="dash", line_color="#8A949E", row=1, col=col)
    figure.update_yaxes(title_text=title, col=1, row=1)
    figure.update_layout(template="plotly_white", height=475, legend={"orientation": "h", "y": -0.21},
                         title=title, margin={"l": 65, "r": 30, "b": 120})
    return figure


def load_replay(output, scenario, strategy):
    traffic = Path(output) / "traffic"
    return read_json(traffic / "network.json"), read_json(traffic / f"{scenario}__{strategy}.json")
