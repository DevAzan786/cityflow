"""Run CityFlow locally or in Kaggle and build the export bundle."""

import argparse
import shutil
import sys
from pathlib import Path

from .benchmark import benchmark, verify
from .native import build_native, cpu_count
from .pipeline import run_demo
from .scenario import write_json

PROFILES = {"full": (True, True), "mpi": (True, False), "cpu": (False, False)}


def prepare(root, scratch, output, profile, dataset, *, install_missing=False):
    scratch, output = Path(scratch), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cuda_enabled, mpi_enabled = False, False
    try:
        mpi_enabled, cuda_enabled = PROFILES[profile]
        binaries, hardware = build_native(root, scratch / "bin", mpi=mpi_enabled, cuda=cuda_enabled,
                                          install_missing=install_missing)
        hardware.update({"profile": profile, "dataset": dataset, "mpi_enabled": mpi_enabled,
                         "cuda_enabled": cuda_enabled, "mpi_hosts": 1 if mpi_enabled else 0})
        write_json(output / "hardware.json", hardware)
        shutil.copyfile(scratch / "bin/compile_commands.json", output / "compile_commands.json")
        checks = verify(binaries, scratch / "verify", output)
    except Exception as error:
        write_json(output / "preflight_error.json", {
            "profile": profile, "dataset": dataset, "mpi_enabled": mpi_enabled,
            "cuda_enabled": cuda_enabled, "error": str(error),
        })
        raise
    previous_error = output / "preflight_error.json"
    previous_error.unlink(missing_ok=True)
    return binaries, hardware, checks


def demo(root, scratch, output, dataset, binaries):
    workers = max(1, min(2, cpu_count()))
    return run_demo(Path(root) / "data" / dataset, binaries, Path(scratch) / "demo", output,
                    threads=workers, ranks=workers if "route_mpi" in binaries else None,
                    gpu=(128, "contiguous") if "signal_cuda" in binaries else None)


def run_all(root, scratch, output, archive, profile, dataset, quick=False, install_missing=False):
    from .export import export_results

    binaries, hardware, checks = prepare(root, scratch, output, profile, dataset,
                                         install_missing=install_missing)
    hardware["benchmark_size"] = "quick" if quick else "full"
    write_json(Path(output) / "hardware.json", hardware)
    traffic = demo(root, scratch, output, dataset, binaries)
    benchmarks = benchmark(binaries, Path(scratch) / "benchmark", Path(output) / "benchmarks", quick=quick)
    export_results(output, archive, hardware, checks, traffic, benchmarks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="full")
    parser.add_argument("--dataset", choices=("islamabad", "tiny"), default="islamabad")
    parser.add_argument("--out", type=Path, default=Path("outputs/local"))
    parser.add_argument("--scratch", type=Path, default=Path("build/local-run"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive = args.out.with_name(args.out.name + ".zip")
    run_all(root, args.scratch, args.out, archive, args.profile, args.dataset, quick=args.quick)
    print(f"Results archive: {archive.resolve()}")


if __name__ == "__main__":
    sys.exit(main())
