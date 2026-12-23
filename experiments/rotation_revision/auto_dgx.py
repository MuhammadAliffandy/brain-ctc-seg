"""Launch the complete controlled experiment pipeline, optionally detached."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from .protocol import read_plan
from .run import write_json


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def workflow(config, execute):
    """Run dependent stages sequentially; a failed stage stops subsequent stages."""
    module = "experiments.rotation_revision."
    output = Path(config["output"])
    matched = str(output / "plan_matched.json")
    shared = ["--manifest", config["manifest"], "--data-root", config["data_root"],
              "--dataset", config["dataset"]]
    execute("audit", [sys.executable, "-u", "-m", module + "run", "audit",
        "--plan", config["plan"], *shared])
    execute("capacity_matching", [sys.executable, "-u", "-m", module + "match_capacity",
        "--plan", config["plan"], "--output", matched, "--tolerance", str(config["tolerance"])])
    execute("preflight", [sys.executable, "-u", "-m", module + "run", "preflight",
        "--plan", matched, *shared, "--device", "cuda:0"])
    plan = read_plan(config["plan"])
    for arm in plan["arms"]:
        for seed in plan["seeds"]:
            common = ["--plan", matched, *shared, "--arm", arm, "--seed", str(seed),
                      "--output", str(output / "runs"), "--device", "cuda:0"]
            execute(f"train/{arm}/{seed}", [sys.executable, "-u", "-m", module + "run", "train", *common])
            execute(f"evaluate/{arm}/{seed}", [sys.executable, "-u", "-m", module + "run", "evaluate", *common])
    execute("comparison", [sys.executable, "-u", "-m", module + "compare",
        "--root", str(output / "runs"), "--plan", matched, "--dataset", config["dataset"],
        "--split", "test", "--output", str(output / "comparison")])


def worker(config):
    output = Path(config["output"])
    state = {"status": "RUNNING", "started_at": timestamp(), "pid": os.getpid()}
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=config["gpu"], PYTHONUNBUFFERED="1")

    def execute(stage, command):
        state.update(stage=stage, updated_at=timestamp(), command=command)
        write_json(output / "status.json", state)
        print(f"[{timestamp()}] {stage}", flush=True)
        subprocess.run(command, env=environment, check=True)

    try:
        workflow(config, execute)
    except BaseException as error:
        state.update(status="FAILED", finished_at=timestamp(), error=str(error))
        write_json(output / "status.json", state)
        raise
    state.update(status="COMPLETED", finished_at=timestamp())
    write_json(output / "status.json", state)
    print(f"[{timestamp()}] All experiments and comparisons completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan")
    parser.add_argument("--manifest")
    parser.add_argument("--data-root")
    parser.add_argument("--dataset")
    parser.add_argument("--output")
    parser.add_argument("--gpu")
    parser.add_argument("--tolerance", type=float)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--worker-config", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_config:
        worker(json.loads(Path(args.worker_config).read_text()))
        return
    if any(getattr(args, key) is None for key in ["plan", "manifest", "data_root", "dataset", "output", "gpu", "tolerance"]):
        parser.error("Specify plan, manifest, data-root, dataset, output, gpu and tolerance")
    if not 0 <= args.tolerance < 1 or not args.gpu.strip():
        parser.error("Specify a GPU and capacity tolerance in [0,1)")
    for name in ["plan", "manifest"]:
        if not Path(getattr(args, name)).is_file():
            parser.error(f"Missing file: {getattr(args, name)}")
    if not Path(args.data_root).is_dir():
        parser.error("data-root must be an existing directory")
    read_plan(args.plan)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {key: getattr(args, key) for key in ["dataset", "gpu", "tolerance"]}
    config.update({key: str(Path(getattr(args, key)).resolve()) for key in ["plan", "manifest", "data_root", "output"]})
    # Freeze the proposed plan for this launch, including the capacity-match input.
    snapshot = output / "plan_input.json"
    snapshot.write_bytes(Path(args.plan).read_bytes())
    config["plan"] = str(snapshot)
    config_path = output / "launch.json"
    write_json(config_path, config)
    write_json(output / "status.json", {"status": "QUEUED", "created_at": timestamp()})
    if args.background:
        with (output / "pipeline.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.rotation_revision.auto_dgx",
                "--worker-config", str(config_path)], cwd=Path(__file__).resolve().parents[2],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (output / "pipeline.pid").write_text(str(process.pid) + "\n")
        print(f"Started background pipeline, PID {process.pid}\nLog: {output / 'pipeline.log'}\nStatus: {output / 'status.json'}")
    else:
        worker(config)


if __name__ == "__main__":
    main()
