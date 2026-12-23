"""Build, preflight and call the C++/OpenMP, CUDA and MPI executables."""

import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from functools import lru_cache

from .scenario import write_json


def run_command(command, *, timeout=120, env=None):
    result = subprocess.run(
        [str(item) for item in command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env
    )

    if result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(map(str, command))}\n"
            f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )

    return result.stdout.strip()


def executable(name):
    found = shutil.which(name)

    if not found and name == "nvcc":
        for base in (
            os.environ.get("CUDA_HOME"),
            os.environ.get("CUDA_PATH"),
            "/usr/local/cuda"
        ):
            if base:
                path = Path(base) / "bin" / (
                    "nvcc.exe" if os.name == "nt" else "nvcc"
                )
                if path.is_file():
                    return str(path)

    return found


def cpu_count():
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )

    quota_file = Path("/sys/fs/cgroup/cpu.max")

    if quota_file.is_file():
        quota, period = quota_file.read_text().split()

        if quota != "max":
            available = min(
                available,
                max(1, int(quota) // int(period))
            )

    return available


def build_native(root, directory, *, mpi=True, cuda=True, install_missing=False):
    root = Path(root).resolve()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)

    mpi_launcher = executable("mpirun") or executable("mpiexec")

    if install_missing and (
        not executable("g++")
        or (mpi and (not executable("mpicxx") or not mpi_launcher))
    ):
        apt = executable("apt-get")

        if not apt:
            raise RuntimeError(
                "Install a C++ compiler and Open MPI before running the notebook."
            )

        prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]

        run_command([*prefix, apt, "update"], timeout=300)

        run_command(
            [
                *prefix,
                apt,
                "install",
                "-y",
                "g++",
                "openmpi-bin",
                "libopenmpi-dev"
            ],
            timeout=300
        )

        mpi_launcher = executable("mpirun") or executable("mpiexec")

    cxx = os.environ.get("CXX") or executable("g++")
    mpicxx = executable("mpicxx") if mpi else None
    nvcc = executable("nvcc") if cuda else None

    if not cxx or (mpi and not (mpicxx and mpi_launcher)) or (cuda and not nvcc):
        raise RuntimeError(
            f"Required tools missing. C++={cxx}, MPI={mpicxx}/{mpi_launcher}, CUDA={nvcc}. "
            "For Kaggle, select an NVIDIA GPU and allow Internet for any missing Open MPI packages."
        )

    suffix = ".exe" if os.name == "nt" else ""

    commands = {
        "sim_seq": [
            cxx, "-O3", "-std=c++14",
            root / "src/simulation/sim.cpp"
        ],
        "sim_omp": [
            cxx, "-O3", "-std=c++14", "-fopenmp",
            root / "src/simulation/sim.cpp"
        ],
        "route_seq": [
            cxx, "-O3", "-std=c++14",
            root / "src/routing/route.cpp"
        ],
        "signal_seq": [
            cxx, "-O3", "-std=c++14",
            root / "src/signals/signal.cpp"
        ],
    }

    if mpi:
        commands["route_mpi"] = [
            mpicxx, "-O3", "-std=c++14", "-DCITYFLOW_MPI",
            root / "src/routing/route.cpp"
        ]

    hardware = {
        "usable_cpus": cpu_count(),
        "compiler": run_command([cxx, "--version"]).splitlines()[0],
        "os": platform.platform(),
        "python": platform.python_version()
    }

    cpu_info = Path("/proc/cpuinfo")

    if cpu_info.is_file():
        hardware["cpu"] = next(
            (
                line.partition(":")[2].strip()
                for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor()
        )
    else:
        hardware["cpu"] = platform.processor()

    # MPI version detection: some Open MPI installations can execute
    # MPI programs even when the --version help files are unavailable.
    if mpi:
        try:
            mpi_version = run_command([mpi_launcher, "--version"])
            hardware["mpi"] = (
                mpi_version.splitlines()[0]
                if mpi_version
                else "Open MPI (version unavailable)"
            )
        except (RuntimeError, IndexError, OSError):
            hardware["mpi"] = "Open MPI (version unavailable)"

    if cuda:
        smi = executable("nvidia-smi")

        if not smi:
            raise RuntimeError(
                "nvidia-smi is unavailable. Enable the Kaggle NVIDIA GPU accelerator."
            )

        gpu = run_command([
            smi,
            "--query-gpu=name,compute_cap,driver_version",
            "--format=csv,noheader"
        ])

        hardware["gpus"] = gpu.splitlines()

        compute = gpu.splitlines()[0].split(",")[1].strip().replace(".", "")

        if not compute.isdigit():
            raise RuntimeError(
                f"Unexpected GPU compute capability: {compute}"
            )

        nvcc_version = run_command([nvcc, "--version"])
        hardware["cuda"] = nvcc_version

        supported = run_command([nvcc, "--list-gpu-arch"]).split()
        arch = f"compute_{compute}"

        if arch not in supported:
            raise RuntimeError(
                f"This CUDA toolkit cannot compile for the visible GPU ({arch}). "
                "Choose a compatible accelerator."
            )

        commands["signal_cuda"] = [
            nvcc, "-O3", "-std=c++14",
            f"-arch=sm_{compute}",
            root / "src/signals/signal_cuda.cu"
        ]

    binaries = {}
    build_log = {}

    for name, command in commands.items():
        output = directory / (name + suffix)

        build_log[name] = list(
            map(str, [*command, "-o", output])
        )

        print(f"Compiling {name}", flush=True)

        run_command(build_log[name], timeout=180)

        binaries[name] = output

    write_json(directory / "compile_commands.json", build_log)

    return binaries, hardware


@lru_cache(maxsize=1)
def mpi_launch_options():
    launcher = executable("mpirun") or executable("mpiexec")

    if not launcher:
        raise RuntimeError("MPI launcher unavailable")

    flags = []

    # MPI version output is unreliable on some installations.
    # Use the standard Open MPI launch options directly.
    flags.append("--use-hwthread-cpus")

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        flags.append("--allow-run-as-root")

    return launcher, flags


def mpi_command(ranks, binary, *args):
    launcher, flags = mpi_launch_options()

    if ranks > cpu_count():
        raise ValueError(
            f"Requested {ranks} MPI ranks on {cpu_count()} usable CPUs"
        )

    return [
        launcher,
        *flags,
        "-n",
        ranks,
        binary,
        *args
    ]


class Simulation:
    def __init__(self, binary, graph, threads=1, schedule="static"):
        self.command = [
            str(binary),
            str(graph),
            str(threads),
            schedule
        ]

        self.errors = tempfile.TemporaryFile()

        self.process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            text=True,
            encoding="utf-8",
            bufsize=1
        )

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        try:
            if kind or self.process.poll() is not None:
                if self.process.poll() is None:
                    self.process.terminate()
            else:
                self.process.stdin.write("end\n")
                self.process.stdin.flush()

            if not kind and self.process.wait(timeout=10):
                raise RuntimeError(self.error_text())

        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()

            self.process.stdin.close()
            self.process.stdout.close()
            self.errors.close()

    def error_text(self):
        self.errors.seek(0)

        return (
            "Simulation process stopped. "
            + self.errors.read().decode("utf-8", errors="replace")
        )

    def send(self, *items):
        try:
            self.process.stdin.write(
                " ".join(map(str, items)) + "\n"
            )
        except BrokenPipeError as error:
            raise RuntimeError(self.error_text()) from error

    def add_demand(self, demand):
        for departure, route in demand:
            self.send("add", departure, len(route), *route)

    def receive(self):
        line = self.process.stdout.readline()

        if not line:
            raise RuntimeError(self.error_text())

        return json.loads(line)

    def run(self, steps, stride=0):
        self.send("run", steps, stride)
        self.process.stdin.flush()

        frames = []

        while True:
            message = self.receive()

            if "run_ms" in message:
                return frames, message["run_ms"]

            frames.append(message)

    def snapshot(self, trace=False):
        self.send("snapshot", int(trace))
        self.process.stdin.flush()

        return self.receive()

    def benchmark(self, steps, repeats):
        self.send("bench", steps, repeats)
        self.process.stdin.flush()

        self.receive()  # Warm-up. The worker team remains available to later trials.

        timings = [
            self.receive()["run_ms"]
            for _ in range(repeats)
        ]

        return self.receive(), timings


def route_batch(binaries, graph, costs, requests, path, repeats=1, ranks=None):
    path = Path(path)

    lines = [
        " ".join(map(str, costs)),
        str(len(requests))
    ]

    lines.extend(
        " ".join(map(str, row))
        for row in requests
    )

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    if ranks is None:
        command = [
            binaries["route_seq"],
            graph,
            path,
            repeats
        ]
    else:
        command = mpi_command(
            ranks,
            binaries["route_mpi"],
            graph,
            path,
            repeats
        )

    result = json.loads(run_command(command))

    packed = result.pop("packed_routes")
    routes = []
    cursor = 0

    while cursor < len(packed):
        cost, length = packed[cursor:cursor + 2]
        cursor += 2

        routes.append((
            cost,
            packed[cursor:cursor + length]
        ))

        cursor += length

    if cursor != len(packed) or len(routes) != len(requests):
        raise RuntimeError(
            "Routing output does not match request count"
        )

    return routes, result


def signal_batch(
    binaries,
    cases,
    candidates,
    cycle,
    horizon,
    path,
    repeats=1,
    gpu=None
):
    path = Path(path)

    rows = [
        f"{cycle} {horizon} {len(cases)} {len(candidates)}"
    ]

    rows.extend(
        " ".join(map(str, row))
        for row in [*cases, *candidates]
    )

    path.write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8"
    )

    command = [
        binaries["signal_seq"],
        path,
        repeats
    ]

    if gpu:
        command = [
            binaries["signal_cuda"],
            path,
            repeats,
            *gpu
        ]

    result = json.loads(run_command(command))

    return result.pop("scores"), result