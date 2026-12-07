"""Reduce the Digitaluz checkpoints across the configured SSH workers."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml


def _ssh(host: str, command: str) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", host, command]


def _transfer(source: str, destination: str) -> None:
    subprocess.run(["scp", "-q", source, destination], check=True)


def main() -> None:
    """Wait for each shard assignment, then gather exact global counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--remote-workdir", required=True)
    parser.add_argument("--scanner", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    hosts = config["farm"]["hosts"]
    if len(args.images) != len(hosts):
        parser.error("Provide one Docker image per farm host")
    work = args.remote_workdir
    leader = hosts[0]

    def run(host: str, command: list[str]) -> None:
        subprocess.run(_ssh(host, shlex.join(command)), check=True)

    def phase(index: int, operation: str, *parameters: str) -> None:
        cmd = [
            "python", "-m", "scripts.exp076.reduce", operation,
            "--config", str(args.config), "--manifest", str(args.manifest),
            "--shard-start", str(index), "--shard-step", str(len(hosts)), *parameters,
        ]
        docker = [
            "docker", "run", "--rm", "--memory=2500m", "--cpus=2",
            "-v", f"{work}:/work", "-w", "/work",
            args.images[index], *cmd,
        ]
        command = shlex.join(docker[:5]) + ' --user "$(id -u):$(id -g)" ' + shlex.join(docker[5:])
        subprocess.run(_ssh(hosts[index], command), check=True)

    def local(index: int) -> None:
        host = hosts[index]
        expected = len(manifest["shards"][index::len(hosts)])
        checkpoints = shlex.quote(f"{work}/shards")
        wait = shlex.join(["docker", "wait", args.scanner])
        command = (
            f"if [ \"$(find {checkpoints} -name 'train-*.json' | wc -l)\" -ne {expected} ]; "
            f"then [ \"$({wait})\" = 0 ] || exit 1; fi"
        )
        subprocess.run(_ssh(host, command), check=True)
        phase(index, "local", "--data", "shards", "--output", f"aggregate/host-{index}")
        print(f"{host}: {expected} verified shards", flush=True)

    def collect(index: int, filenames: tuple[str, ...]) -> None:
        host = hosts[index]
        if index:
            rel = f"aggregate/host-{index}"
            run(leader, ["mkdir", "-p", f"{work}/{rel}"])
            for name in filenames:
                _transfer(f"{host}:{work}/{rel}/{name}", f"{leader}:{work}/{rel}/{name}")

    def exact(index: int) -> None:
        host = hosts[index]
        path = f"{work}/global/global_candidates.tsv.gz"
        if index:
            run(host, ["mkdir", "-p", f"{work}/global"])
            _transfer(f"{leader}:{path}", f"{host}:{path}")
        phase(
            index, "exact", "--data", "shards", "--output", f"aggregate/host-{index}",
            "--shortlist", "global/global_candidates.tsv.gz",
        )
        collect(index, ("exact.tsv.gz",))
        print(f"{host}: exact counts gathered", flush=True)

    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        list(pool.map(local, range(len(hosts))))
        list(pool.map(lambda i: collect(i, ("local_lower.tsv.gz", "local_status.json")), range(len(hosts))))
        phase(0, "candidates", "--data", "aggregate", "--output", "global")
        list(pool.map(exact, range(len(hosts))))
        phase(0, "combine", "--data", "aggregate", "--output", "global")
    print(f"{leader}:{work}/global/scan.json", flush=True)


if __name__ == "__main__":
    main()
