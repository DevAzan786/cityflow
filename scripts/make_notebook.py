"""Build the self-contained Kaggle notebook and the uploadable project ZIP."""

import base64
import hashlib
import io
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "CityFlow_Kaggle.ipynb"


def sources(embedded=False):
    base_files = ["CMakeLists.txt", "requirements.txt", "requirements-dashboard.txt", "README.md"]
    yield from (ROOT / name for name in base_files)
    for name in ("src", "cityflow", "data", "scripts", "tests", "docs"):
        for path in sorted((ROOT / name).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if embedded and (name in ("tests", "docs") or path.name.endswith(".xml.gz")):
                continue
            yield path


def build_payload():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=8) as archive:
        for path in sources(embedded=True):
            archive.write(path, path.relative_to(ROOT).as_posix())
    return buffer.getvalue()


def build_notebook():
    payload = build_payload()
    data = "\n".join(textwrap.wrap(base64.b64encode(payload).decode("ascii"), 110))
    digest = hashlib.sha256(payload).hexdigest()
    notebook = nbf.v4.new_notebook()
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata["language_info"] = {"name": "python"}
    notebook.cells = [
        nbf.v4.new_markdown_cell("""# CityFlow

Urban traffic simulation, signal optimization and dynamic routing  
Parallel and Distributed Computing · Muhammad Zeyyan

1. In Kaggle, set **Accelerator** to an NVIDIA GPU. A **T4** is preferred when offered.
2. Allow Internet for setup if the session needs Open MPI or Plotly.
3. Select **Save Version → Save & Run All**. The saved run publishes the ZIP and its unpacked files in **Output**.

The notebook includes the source and prepared Islamabad OSM/SUMO inputs. Local MPI uses multiple processes on one host. The full profile exercises native OpenMP, CUDA and MPI. An explicit reduced profile can be selected for a CPU session."""),
        nbf.v4.new_code_cell("""import os
from pathlib import Path

PROFILE = os.getenv("CITYFLOW_NOTEBOOK_PROFILE", "full")  # full | mpi | cpu
DATASET = os.getenv("CITYFLOW_NOTEBOOK_DATASET", "islamabad")  # islamabad | tiny
QUICK = os.getenv("CITYFLOW_NOTEBOOK_QUICK", "0") == "1"
KAGGLE = Path("/kaggle/working").is_dir()
WORK = Path(os.getenv("CITYFLOW_WORK_DIR", "/kaggle/working" if KAGGLE else "outputs/notebook")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
OUTPUT = WORK / "cityflow_results"
ARCHIVE = WORK / "CityFlow_Results.zip"
print(f"Profile={PROFILE} · Dataset={DATASET} · Quick benchmarks={QUICK}")
print(f"Export destination: {WORK}")"""),
        nbf.v4.new_markdown_cell("""## Stage the embedded source and scenarios

The following cell reconstructs the run inputs in a temporary directory and verifies their checksum. It is generated from the project folder."""),
        nbf.v4.new_code_cell(f"""import base64
import hashlib
import io
import sys
import tempfile
import zipfile

PAYLOAD = '''
{data}
'''
payload = base64.b64decode(PAYLOAD)
source_sha256 = hashlib.sha256(payload).hexdigest()
if source_sha256 != "{digest}":
    raise RuntimeError("CityFlow embedded archive checksum mismatch.")
session = tempfile.TemporaryDirectory(prefix="cityflow-")
ROOT = Path(session.name) / "project"
SCRATCH = Path(session.name) / "scratch"
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(ROOT)
del PAYLOAD, payload
sys.path.insert(0, str(ROOT))
print("Verified embedded source and prepared scenarios.")""", metadata={"jupyter": {"source_hidden": True}}),
        nbf.v4.new_markdown_cell("""## Compile and verify the native engines

The tests exercise simulation parity, legal turns, unreachable routes, closure handling and signal scoring. The full profile verifies both CUDA memory access patterns and MPI routing before the experiments. A failed build or smoke test writes a diagnostic under the results directory."""),
        nbf.v4.new_code_cell("""import importlib.util
import subprocess

from cityflow.run import prepare
from cityflow.scenario import write_json

binaries, hardware, checks = prepare(ROOT, SCRATCH, OUTPUT, PROFILE, DATASET, install_missing=KAGGLE)
hardware["benchmark_size"] = "quick" if QUICK else "full"
hardware["embedded_source_sha256"] = source_sha256
write_json(OUTPUT / "hardware.json", hardware)
for check in checks:
    print(f"{check['status'].upper():8} {check['check']}")
print(hardware)
if importlib.util.find_spec("plotly") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)"""),
        nbf.v4.new_markdown_cell("""## Run traffic scenarios

Normal, peak and road closure scenarios each compare fixed signals and original routes, fixed signals and dynamic routing, and adaptive signals and dynamic routing. All strategies for a scenario use identical demand."""),
        nbf.v4.new_code_cell("""from cityflow.run import demo
from IPython.display import display

traffic = demo(ROOT, SCRATCH, OUTPUT, DATASET, binaries)
for row in traffic:
    print(f"{row['scenario']:8} {row['strategy']:18} "
          f"completed={row['completed']:4} wait={row['mean_wait_s_per_released']:7.2f}s "
          f"reroutes={row['reroutes']:4}")"""),
        nbf.v4.new_markdown_cell("""## Benchmark OpenMP, CUDA and MPI

Each configuration runs one warm-up and five measured trials. Timing excludes setup and plotting. GPU kernel and transfer times and MPI communication and rank loads are exported separately. The reduced profiles produce clearly labeled results for the engines they ran."""),
        nbf.v4.new_code_cell("""from cityflow.benchmark import benchmark

benchmarks = benchmark(binaries, SCRATCH / "benchmark", OUTPUT / "benchmarks", quick=QUICK)
print(f"Recorded {len(benchmarks)} configurations with five measured trials each.")"""),
        nbf.v4.new_markdown_cell("""## Save the results and show the dashboard

Download `CityFlow_Results.zip` from the saved notebook's **Output** panel. Extract it and open `dashboard.html` in a browser. The same bundle has the report, a browser presentation, CSV tables, full replay traces, signal and route decisions, environment information, correctness checks, and a SHA-256 manifest."""),
        nbf.v4.new_code_cell("""from cityflow.export import export_results
from IPython.display import FileLink

replay, controls, outcomes, speedup = export_results(OUTPUT, ARCHIVE, hardware, checks, traffic, benchmarks)
print(f"Saved {ARCHIVE} ({ARCHIVE.stat().st_size / 1024**2:.2f} MiB)")
if KAGGLE:
    display(FileLink(str(ARCHIVE.relative_to(WORK))))
else:
    display(FileLink(str(ARCHIVE)))
if KAGGLE:
    replay.show(renderer="notebook", auto_play=False)
    controls.show(renderer="notebook")
    outcomes.show(renderer="notebook")
    speedup.show(renderer="notebook")"""),
        nbf.v4.new_markdown_cell("""## Explore a different traffic replay

Set the scenario and strategy below. This cell reads the saved simulation trace and renders it without repeating the experiments."""),
        nbf.v4.new_code_cell("""from cityflow.visualization import load_replay, map_figure

SHOW_SCENARIO = "peak"  # normal | peak | closure
SHOW_STRATEGY = "adaptive_reroute"  # fixed_original | fixed_reroute | adaptive_reroute
if KAGGLE:
    map_figure(*load_replay(OUTPUT, SHOW_SCENARIO, SHOW_STRATEGY)).show(renderer="notebook", auto_play=False)"""),
    ]
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)


def build_project_zip():
    destination = ROOT / "CityFlow_Project.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=8) as archive:
        for path in [NOTEBOOK, *sources()]:
            archive.write(path, "CityFlow/" + path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    required = [ROOT / "data/islamabad" / name for name in
                ("network.json", "normal.json", "peak.json", "closure.json", "provenance.json")]
    if not all(path.is_file() for path in required):
        raise SystemExit("Prepare the Islamabad network and scenarios before building the notebook.")
    build_notebook()
    build_project_zip()
    print(f"Built {NOTEBOOK.name} and CityFlow_Project.zip")
