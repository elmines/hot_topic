#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import shlex
import stat


JOBS = [
    {
        "duration": "12:00:00",
        "judge": "google/gemma-4-31B-it",
        "proposer": "openai/gpt-oss-120b",
        "server_script": "gemma.sh",
        "partition": "b200",
        "gres": "gpu:1",
    },
]


def shell_quote(value):
    return shlex.quote(str(value))


def chmodx(out_path):
    os.chmod(out_path, os.stat(out_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def write_code(out_path, bash_code):
    with out_path.open("w") as handle:
        handle.write(bash_code)
    chmodx(out_path)


def load_config(repo_dir):
    with (repo_dir / "config.json").open() as handle:
        return json.load(handle)


def build_script(
    repo_dir, transcript_root, ad_spans, duration, partition, email, input_paths,
    port_number, model, server_script, gres,
):
    if input_paths:
        command = [
            "uv", "run", "python", "-m",             "hot_topic.reject_quote",
            "--base-url", f"http://0.0.0.0:{port_number}/v1",
            "--root", shell_quote(transcript_root),
            "--ad-spans", shell_quote(ad_spans),
            "-i", *(shell_quote(path) for path in input_paths),
            "--resume"
        ]
        command_str = " \\\n\t".join(command)
    else:
        command_str = "echo 'No files assigned to this job.'"

    return f"""#!/bin/bash

#SBATCH --time={shell_quote(duration)}
#SBATCH --job-name=reject_quote_{shell_quote(model.replace('/', '--'))}
#SBATCH --partition={shell_quote(partition)}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres={shell_quote(gres)}
#SBATCH --mem=48gb
#SBATCH --mail-user={shell_quote(email)}
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err

module load cuda/13.0.2 git
export XDG_RUNTIME_DIR=$SLURM_TMPDIR
echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
date
hostname
script_dir=$(realpath $(dirname $0))
cd {shell_quote(repo_dir)}
pwd

server_pid=""
cleanup() {{
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}}
trap cleanup EXIT

vllm_log_path={shell_quote(repo_dir)}/slurm_scripts/$SLURM_JOB_NAME.$SLURM_JOB_ID.vllm.log
MODEL={shell_quote(model)} RUN_PREFIX="exec" API_PORT={port_number} server_scripts/{shell_quote(server_script)} >$vllm_log_path 2>&1 &
server_pid=$!
echo Writing vllm output to $vllm_log_path
minutes=5
echo Sleeping $minutes minutes to let vllm start
sleep ${{minutes}}m

{command_str}
"""


def parse_args(repo_dir):
    parser = argparse.ArgumentParser(description="Generate Slurm scripts for reject_quote jobs.")
    parser.add_argument(
        "--root", default=repo_dir / "out" / "whisper_segmented", type=Path,
        help="Root directory for transcript paths in the input CSVs",
    )
    parser.add_argument(
        "--quotes-root", default=repo_dir / "out", type=Path,
        help="Root directory containing generated topic quote CSVs",
    )
    parser.add_argument(
        "--ad-spans", default=repo_dir / "out" / "ad_spans", type=Path,
        help="Directory containing ad-span JSON files",
    )
    return parser.parse_args()


def main():
    repo_dir = Path(__file__).resolve().parent.parent
    args = parse_args(repo_dir)
    transcript_root = (repo_dir / args.root if not args.root.is_absolute() else args.root).expanduser().resolve()
    if not transcript_root.is_dir():
        raise SystemExit(f"transcript root does not exist or is not a directory: {transcript_root}")
    quotes_root = (repo_dir / args.quotes_root if not args.quotes_root.is_absolute() else args.quotes_root).expanduser().resolve()
    if not quotes_root.is_dir():
        raise SystemExit(f"quotes root does not exist or is not a directory: {quotes_root}")
    ad_spans = (repo_dir / args.ad_spans if not args.ad_spans.is_absolute() else args.ad_spans).expanduser().resolve()
    if not ad_spans.is_dir():
        raise SystemExit(f"ad-spans directory does not exist or is not a directory: {ad_spans}")
    config = load_config(repo_dir)
    slurm_dir = repo_dir / "slurm_scripts"
    slurm_dir.mkdir(parents=True, exist_ok=True)

    partitions = {"rtx": config["rtx_partition"], "b200": config["b200_partition"]}
    for job_number, job in enumerate(JOBS, start=1):
        judge_model = job["judge"]
        proposer_model = job["proposer"]
        port_number = 23200 + job_number
        input_paths = [
            quotes_root / f"gen--{proposer_model.replace('/', '--')}" / "topic_quotes.csv"
        ]
        script_path = slurm_dir / f"reject_quote_{judge_model.replace('/', '--')}.sh"
        script = build_script(
            repo_dir, transcript_root, ad_spans, job["duration"], partitions[job["partition"]],
            config["email"], input_paths, port_number,
            judge_model, job["server_script"], job["gres"],
        )
        write_code(script_path, script)
        print(f"Judge: {judge_model}; proposer: {proposer_model}")
        print(f"Wrote script to: {script_path}")


if __name__ == "__main__":
    main()
