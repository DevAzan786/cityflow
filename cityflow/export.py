"""Create self-contained browser reports and a verifiable results bundle."""

import hashlib
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .scenario import write_json
from .visualization import benchmark_figure, control_figure, load_replay, map_figure, traffic_figure

STYLE = """
:root {color-scheme:light;font-family:system-ui,sans-serif;color:#16304b;background:#f1f5f7}
body {margin:0;line-height:1.55}
main {max-width:1240px;margin:auto;padding:48px 24px 72px}
header {padding:40px;background:#153553;color:white;border-radius:12px;margin-bottom:24px}
h1 {font-size:clamp(2rem,5vw,3.6rem);margin:0 0 12px;line-height:1.05}
h2 {font-size:1.7rem;margin-top:0}
h3 {font-size:1.14rem}
a {color:#075f76}
section {margin:20px 0;padding:24px;background:white;border:1px solid #dbe4e9;border-radius:10px}
header p {max-width:74ch;margin-bottom:0}
p,li {max-width:95ch}
.table-wrap {overflow:auto}
table {border-collapse:collapse;width:100%;font-size:.93rem;text-align:left}
th,td {padding:8px 10px;border-bottom:1px solid #dbe4e9;vertical-align:top}
th {background:#eaf1f5}
.links a {margin-right:18px}
code {overflow-wrap:anywhere}
@media print {
 :root{background:white} main{padding:10px} header{color:#16304b;background:white;padding:0}
 section{border:0;padding:0;margin:20px 0} tr{break-inside:avoid}
}
"""


def page(title, subtitle, body, extra_css="", script=""):
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(title)}</title><style>{STYLE}{extra_css}</style></head>'
        f'<body><main><header><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>'
        f'{body}</main>{script}</body></html>'
    )


def table(headers, rows):
    head = "".join(f"<th>{escape(str(item))}</th>" for item in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(item))}</td>" for item in row) + "</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def best_configs(rows):
    workloads = {module: max(row["workload"] for row in rows if row["module"] == module)
                 for module in ("simulation", "signals", "routing")}
    return [
        min(configs, key=lambda row: row["median_ms"])
        for module, workload in workloads.items()
        if (configs := [row for row in rows if row["module"] == module and row["workload"] == workload
                        and row["implementation"] != "sequential"])
    ]


def result_table(benchmarks):
    return table(
        ["Module", "Largest workload", "Fastest parallel configuration", "Median (ms)", "Speedup"],
        [[row["module"], row["workload"],
          f'{row["implementation"]} {row["workers"] if row["implementation"] != "CUDA" else ""} {row["tuning"]}',
          f'{row["median_ms"]:.3f}', f'{row["speedup"]:.2f}×'] for row in best_configs(benchmarks)],
    )


def outcome_table(traffic):
    return table(
        ["Scenario", "Strategy", "Released", "Completed", "Mean wait (s)", "Completed travel (s)",
         "Mean stopped vehicles", "Reroutes"],
        [[row["scenario"], row["strategy"], row["released"], row["completed"],
          row["mean_wait_s_per_released"], row["mean_completed_travel_s"],
          row["mean_stopped_on_roads"], row["reroutes"]] for row in traffic],
    )


def generate_report(output, hardware, checks, traffic, benchmarks):
    output = Path(output)
    environment = table(["Field", "Value"], [[key, value] for key, value in hardware.items()])
    verification = table(["Check", "Result", "Evidence"],
                         [[row["check"], row["status"], row["detail"]] for row in checks])
    html = page("CityFlow project report", "Parallel and Distributed Computing · Muhammad Zeyyan",
        f"""<section><h2>Project and dataset</h2>
        <p>CityFlow is an offline prototype for traffic movement, signal timing and congestion-aware
        routing. This run used <strong>{escape(hardware['dataset'])}</strong> data.</p>
        <p>The Islamabad scenario uses OpenStreetMap road geometry and SUMO-generated passenger trip
        demand. The grid fixture provides controlled inputs. See the exported network and provenance.</p>
        <p><a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors · ODbL</a> ·
        <a href="https://eclipse.dev/sumo/docs/">Eclipse SUMO</a></p></section>
        <section><h2>Design and implementation</h2>
        <p>The common graph stores directed roads and permitted road-to-road turns. In each two-second
        step, OpenMP proposes movements from the previous state, a serial commit resolves destination-cell
        conflicts and a reduction counts stopped vehicles. Both simulation modes share these rules.</p>
        <p>The CUDA kernel evaluates independent two-phase timing candidates with discrete queue
        arithmetic. The simulator applies selected green splits at control intervals. The model
        approximates intersection phases from road approach direction and uses one occupancy stream
        per directed road.</p>
        <p>Dijkstra uses positive congestion weights and skips closed roads. MPI broadcasts the graph
        and costs, scatters request batches and gathers variable-length paths. Active vehicles on a road
        at the time it closes can clear it. When enabled, MPI ranks use one host.</p></section>
        <section><h2>Correctness</h2>{verification}</section>
        <section><h2>Traffic outcomes</h2>{outcome_table(traffic)}
        <p>Mean wait counts stopped road steps and time waiting to enter, divided by released vehicles.
        Mean completed travel time measures elapsed time from scheduled departure to trip completion.
        Read travel times alongside completed trip counts because the set of completed trips can differ.</p>
        </section><section><h2>Performance results</h2>{result_table(benchmarks)}
        <p>Every configuration has one warm-up and five measured trials. Speedup divides the sequential
        median by the parallel median at the same workload. Throughput counts active vehicle updates,
        candidate evaluations or complete routing requests per second. Efficiency divides speedup by the
        number of OpenMP threads or MPI ranks.</p>
        <p>CUDA total time includes host-device transfers and synchronization. Kernel and transfer times
        are also exported. MPI total includes scatter, local computation, rank synchronization and gather.
        Snapshot broadcast is logged separately. Native times exclude input parsing, process launch and
        visualization. See the CSVs for all configurations and trials.</p></section>
        <section><h2>Run environment</h2>{environment}</section>
        <section><h2>Reproduce this run</h2>
        <p>Use the project notebook with the matching dataset and run profile. The output manifest lists
        the files and their SHA-256 hashes.</p>
        <p class="links"><a href="dashboard.html">Interactive results</a>
        <a href="presentation.html">Project presentation</a>
        <a href="benchmarks/benchmark_summary.csv">Benchmark CSV</a>
        <a href="traffic/summary.csv">Traffic CSV</a></p></section>""")
    (output / "report.html").write_text(html, encoding="utf-8")


def generate_presentation(output, hardware, traffic, benchmarks):
    closure = [row for row in traffic if row["scenario"] == "closure"]
    css = """
    main{max-width:1120px}.slide{min-height:450px;margin:0;padding:40px;display:none}
    .slide.current{display:block} .slide p,.slide li{font-size:1.18rem}
    nav{display:flex;align-items:center;gap:16px;margin-top:20px}
    button{background:#153553;color:white;border:0;border-radius:6px;padding:10px 16px;font:inherit;cursor:pointer}
    @media print{.slide{display:block;break-after:page}nav{display:none}header{break-after:page}}
    """
    script = """<script>
    const slides = Array.from(document.querySelectorAll('.slide'));
    let selected = 0;
    function move(n) {
        selected = Math.max(0, Math.min(slides.length - 1, selected + n));
        slides.forEach((slide, index) => slide.classList.toggle('current', index === selected));
        document.getElementById('count').textContent = (selected + 1) + ' / ' + slides.length;
    }
    document.addEventListener('keydown', e => {
        if (e.key === 'ArrowRight') move(1);
        if (e.key === 'ArrowLeft') move(-1);
    });
    move(0);
    </script>"""
    content = f"""
    <section class="slide current"><h2>What the prototype measures</h2>
    <p>How do signal timing and rerouting affect traffic in a neighborhood, and how do three parallel
    approaches change the time required to run the calculations?</p>
    <p>Run dataset: {escape(hardware["dataset"])}. Profile: {escape(hardware["profile"])}.</p>
    <p><a href="dashboard.html">Open the interactive demo</a></p></section>
    <section class="slide"><h2>One graph, three computational modules</h2>
    <ul><li><strong>OpenMP</strong> updates directed roads, resolves intersection conflicts and counts queues.</li>
    <li><strong>CUDA</strong> evaluates independent candidate signal plans from recent queue and arrival data.</li>
    <li><strong>MPI</strong> distributes congestion-weighted shortest-path requests across ranks on one host.</li></ul>
    <p>At control intervals, the simulator applies the selected timing plans and feasible route changes.</p>
    </section>
    <section class="slide"><h2>Road closure experiment</h2>{outcome_table(closure)}
    <p>All three strategies use the same departure demand and closure schedule. The two dynamic routing
    strategies compare fixed and adaptive signals.</p></section>
    <section class="slide"><h2>Parallel performance at the largest tested workloads</h2>
    {result_table(benchmarks)}
    <p>Reported times are medians of five trials. A speedup below 1 means the sequential version finished sooner.</p>
    <p><a href="benchmarks/benchmark_summary.csv">All workloads and configurations</a></p></section>
    <section class="slide"><h2>Reproducing the results</h2>
    <ul><li>Run the notebook on Kaggle and inspect the recorded environment and correctness checks.</li>
    <li>Replay normal, peak and closure traffic and open the benchmark tables.</li>
    <li>Use the exported report, dashboard and CSVs from the same run.</li></ul>
    <p><a href="report.html">Open the project report</a></p></section>
    <nav><button onclick="move(-1)">Previous</button><output id="count"></output>
    <button onclick="move(1)">Next</button></nav>
    """
    (Path(output) / "presentation.html").write_text(
        page("CityFlow", "Urban traffic simulation, signal optimization and dynamic routing · Muhammad Zeyyan",
             content, css, script), encoding="utf-8")


def export_dashboard(output, traffic, benchmarks):
    output = Path(output)
    map_data = load_replay(output, "closure", "adaptive_reroute")
    figures = [
        ("Road closure replay", map_figure(*map_data)),
        ("Signal settings and route decisions", control_figure(*map_data)),
        ("Traffic outcomes by scenario and strategy", traffic_figure(traffic)),
        ("Speedup by workload", benchmark_figure(benchmarks)),
        ("Median runtime by workload", benchmark_figure(benchmarks, "median_ms")),
        ("Throughput by workload", benchmark_figure(benchmarks, "throughput_per_s")),
    ]
    sections = [
        f"<section><h2>{title}</h2>"
        f"{figure.to_html(full_html=False, include_plotlyjs=index == 0, auto_play=False)}</section>"
        for index, (title, figure) in enumerate(figures)
    ]
    content = (
        '<section class="links"><a href="report.html">Project report</a>'
        '<a href="presentation.html">Presentation</a><a href="traffic/summary.csv">Traffic CSV</a>'
        '<a href="benchmarks/benchmark_summary.csv">Benchmark CSV</a></section>'
        + "".join(sections)
    )
    (output / "dashboard.html").write_text(page(
        "CityFlow results", "Traffic replay and native performance from this run.", content), encoding="utf-8")
    return tuple(figure for _, figure in figures[:4])


def export_results(output, archive, hardware, checks, traffic, benchmarks):
    output, archive = Path(output), Path(archive)
    figures = export_dashboard(output, traffic, benchmarks)
    generate_report(output, hardware, checks, traffic, benchmarks)
    generate_presentation(output, hardware, traffic, benchmarks)
    records = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            records[path.relative_to(output).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = output / "manifest.json"
    write_json(manifest_path, {"schema": 1, "profile": hardware["profile"],
                              "dataset": hardware["dataset"], "sha256": records})
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=5) as bundle:
        for relative in [*records, "manifest.json"]:
            bundle.write(output / relative, relative)
    temporary.replace(archive)
    return figures
