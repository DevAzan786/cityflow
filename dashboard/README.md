# CityFlow React dashboard

The dashboard reads the saved Kaggle export from `../CityFlow_Results` and verifies each copied file against its manifest. It uses the saved trajectories, signal plans, route decisions, and timing trials. OpenMP, CUDA, and MPI benchmarks run in the Kaggle notebook.

## Run locally

Use Node.js 22.12 or newer. From this directory, run:

```powershell
npm.cmd ci
npm.cmd run dev -- --port 5173
```

Open [http://localhost:5173](http://localhost:5173). The overview opens on the road-closure replay. Play or scrub the timeline, click roads to inspect them, use **Layers** to change the map display, or select an event to jump to its frame. Under **Signals**, select a junction to highlight it and inspect its current timing split.

**Scenario lab** compares traffic outcomes across all strategies. **Benchmarks** filters by module, workload, and metric. Select a configuration to see its five measured trials and available overhead timings. **Run evidence** shows correctness checks and the execution environment.

## Use another Kaggle export

Extract a compatible Islamabad export to a local directory and set the path before starting the server or building:

```powershell
$env:CITYFLOW_RESULTS_DIR = 'D:\path\to\CityFlow_Results'
npm.cmd run dev
```

## Build for static hosting

```powershell
npm.cmd run build
npm.cmd run preview
```

The production files are in `dist/`. Serve that directory over HTTP. The build bundles the replay data beside the application, and the hash-based navigation supports direct links to the views on a static host.
