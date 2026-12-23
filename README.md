# 🚦 CityFlow

### Parallel and Distributed Traffic Simulation

CityFlow is a parallel and distributed computing project that models urban traffic, compares traffic-signal and routing strategies, and benchmarks sequential and parallel implementations. Its bundled Islamabad road network and synthetic test network make it possible to explore the same workflows locally or in a Kaggle notebook.

> **Project focus:** reproducible traffic experiments, measurable performance comparisons, and clear run evidence.

## ✨ Highlights

- 🚗 Simulate normal, peak, and road-closure traffic scenarios.
- 🚦 Compare fixed and adaptive signal timing with original and dynamically rerouted vehicle paths.
- ⚙️ Run sequential and OpenMP simulation, sequential and MPI routing, and sequential and CUDA signal evaluation when the required toolchains are available.
- 📊 Measure benchmark trials and report speedup, throughput, efficiency, and overhead.
- 🗺️ Explore exported traffic replays, scenario comparisons, signal plans, and benchmark evidence in an interactive dashboard.
- ✅ Verify native implementations against correctness checks before running experiments.

## 🧰 Technology

| Area | Tools |
|---|---|
| Native computation | C++14, OpenMP, MPI, CUDA, and CMake |
| Experiment pipeline | Python 3.10+ |
| Interactive dashboard | React, Vite, and Node.js 22.12+ |
| Bundled experiment data | OpenStreetMap-derived Islamabad network and a seeded synthetic grid |

CUDA and MPI are optional for reduced CPU profiles; they are required for the full native profile.

## 🚀 Quick start

### 1. Install Python dependencies

From the project root:

```powershell
python -m pip install -r requirements.txt
```

### 2. Run a CPU profile

The CPU profile requires a C++ compiler with OpenMP support. It runs the simulation and sequential routing/signal implementations:

```powershell
python -m cityflow.run --profile cpu --dataset islamabad --quick
```

For the small synthetic fixture:

```powershell
python -m cityflow.run --profile cpu --dataset tiny --quick
```

The run writes an unpacked result bundle to `outputs/local/` and an archive to `outputs/local.zip`.

### 3. Run the tests

```powershell
python -m unittest discover -s tests
```

## 🧪 Run profiles

| Profile | Native components | Requirements |
|---|---|---|
| `cpu` | OpenMP simulation; sequential routing and signal evaluation | C++ compiler and OpenMP |
| `mpi` | OpenMP simulation; MPI routing; sequential signal evaluation | CPU requirements plus an MPI implementation |
| `full` | OpenMP simulation; MPI routing; CUDA signal evaluation | CPU requirements, MPI, and a compatible NVIDIA CUDA toolkit/GPU |

The CLI defaults to `full` and the `islamabad` dataset. Use `--quick` for smaller benchmark workloads; it still records five trials per configuration.

```powershell
python -m cityflow.run --profile mpi --dataset islamabad --quick
python -m cityflow.run --profile full --dataset islamabad
```

The full CLI workflow depends on the system toolchains being discoverable at build time. A Linux environment is recommended for the complete build. In Kaggle, CUDA runs also require a visible NVIDIA GPU and `nvcc`.

## 📓 Kaggle notebook

`CityFlow_Kaggle.ipynb` provides a hosted workflow that builds, verifies, runs the experiments, and exports their results.

1. Import the notebook into Kaggle.
2. Select an NVIDIA GPU and enable Internet if the runtime needs to install Open MPI or Plotly.
3. Keep `PROFILE = "full"`, `DATASET = "islamabad"`, and `QUICK = False` for a full run. Choose `mpi` or `cpu` when a GPU is unavailable.
4. Use **Save Version → Save & Run All** to preserve results from a fresh session.
5. Download and extract `CityFlow_Results.zip` from the saved version's output.

The notebook reports the detected GPU, CPU allocation, toolkit, and compiler information. If preflight fails, inspect the notebook traceback and `preflight_error.json` in the output.

## 📊 Results and dashboard

The experiment export contains:

| File or directory | Contents |
|---|---|
| `dashboard.html` | Offline interactive traffic replay and performance plots |
| `report.html`, `presentation.html` | Generated project report and browser presentation |
| `traffic/summary.csv` | Outcomes for all nine scenario/strategy combinations |
| `traffic/*.json` | Network, replay frames, signal plans, and rerouting decisions |
| `benchmarks/timing_trials.csv` | Individual measured trials and auxiliary timings |
| `benchmarks/benchmark_summary.csv` | Median runtime, speedup, throughput, efficiency, and overhead |
| `benchmarks/mpi_rank_load.csv` | MPI rank request counts and measured compute times |
| `hardware.json`, `compile_commands.json` | Run profile, detected resources, toolchain, and compiler commands |
| `correctness.json` | Passed and explicitly skipped correctness checks |
| `manifest.json` | Export file list and SHA-256 checksums |

### React dashboard

To run the dashboard locally, first generate an experiment export as described above. Then:

```powershell
Set-Location dashboard
npm.cmd ci
npm.cmd run dev -- --port 5173
```

Open [http://localhost:5173](http://localhost:5173). To use another compatible export, set `CITYFLOW_RESULTS_DIR` before starting or building the dashboard:

```powershell
$env:CITYFLOW_RESULTS_DIR = 'D:\path\to\CityFlow_Results'
npm.cmd run dev
```

Build static dashboard files with:

```powershell
npm.cmd run build
npm.cmd run preview
```

### Optional Streamlit dashboard

The project also includes a Python dashboard:

```powershell
python -m pip install -r requirements-dashboard.txt
python -m streamlit run cityflow/dashboard.py
```

Choose the local run directory or an extracted Kaggle result bundle in the dashboard.

## 🗂️ Repository layout

```text
cityflow/                 Python experiment, benchmark, and dashboard modules
data/
  islamabad/              Prepared map network and scenario inputs
  tiny/                   Seeded synthetic network and scenario inputs
dashboard/                React/Vite interactive dashboard
docs/                     Experiment methodology
scripts/                  Notebook generation and SUMO preparation utilities
src/                      C++ simulation, routing, and signal implementations
tests/                    Python tests
CityFlow_Kaggle.ipynb     Hosted experiment workflow
```

## 📐 Experiment notes

Each of the normal, peak, and closure scenarios is evaluated with three strategies: fixed signals with original routes, fixed signals with dynamic rerouting, and adaptive signals with dynamic rerouting. The closure scenario uses the same demand as peak traffic. See [experiment methodology](docs/METHODOLOGY.md) for metric definitions and assumptions.

The Islamabad road geometry and network data are derived from OpenStreetMap. Preserve the attribution and licensing terms when redistributing derived map data. See [data sources and regeneration](data/SOURCES.md) for details.

## 🛠️ Native CMake build

For a CPU-only native build:

```powershell
cmake -S . -B build/cmake -DCITYFLOW_CUDA=OFF -DCITYFLOW_MPI=OFF
cmake --build build/cmake --config Release
```

MPI and CUDA builds can be enabled with `-DCITYFLOW_MPI=ON` and `-DCITYFLOW_CUDA=ON` when their respective toolchains are installed and configured.

## 🔄 Regenerate the notebook

After changing source code or ready-to-run data, regenerate the notebook with:

```powershell
python -m pip install nbformat
python scripts/make_notebook.py
```

## 📄 License and data attribution

No separate software license is declared in this repository. The bundled Islamabad road data is derived from © OpenStreetMap contributors and is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Refer to [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright) and [data sources](data/SOURCES.md) before redistributing data or derived works.
