"""Generate private, standalone DTU LSF jobs without overwriting local edits."""

from pathlib import Path

GPU_REQUEST = """#BSUB -q gpuv100
#BSUB -R "select[model==XeonGold6142]"
#BSUB -gpu "num=1:mode=exclusive_process"
"""

JOBS = {
    "prepare": "prepare --dataset mg --contrast solo-coordination",
    "check": "check",
    "baseline_cv": "baseline --feature-mode bandpower --num-threads 4",
    "time_bandpower_cv": "baseline --feature-mode time-bandpower --num-threads 4",
    "smoke": (
        "train --model labram --fold 0 --epochs 1 --warmup-epochs 0 --batch-size 2 "
        "--update-freq 2 --smoke-windows-per-class 2 --device cuda --num-workers 0"
    ),
    "eegnet_cv": "cv --model eegnet --device cuda --num-workers 4",
    "labram_probe_cv": "cv --model labram-probe --device cuda --num-workers 4",
    "labram_cv": "cv --model labram --device cuda --num-workers 4",
    "labram_random_cv": "cv --model labram --initialization random --device cuda --num-workers 4",
}


def render(name: str, arguments: str) -> str:
    """Use the original V100 and CPU allocations with an activated Python venv."""
    gpu = "--device cuda" in arguments
    hours = "01" if name in {"smoke", "check"} else "16" if gpu else "04"
    return f"""#!/usr/bin/env bash
#BSUB -J {name}
#BSUB -o logs/{name}_%J.out
#BSUB -e logs/{name}_%J.err
#BSUB -n 4
{GPU_REQUEST if gpu else ""}#BSUB -W {hours}:00
#BSUB -R "rusage[mem=10GB]"
#BSUB -R "span[hosts=1]"

set -eo pipefail
# Submit from the repository root. Override these two paths here or before bsub.
PROJECT_DIR="${{PROJECT_DIR:-${{LS_SUBCWD:-$PWD}}}}"
cd "$PROJECT_DIR"
VENV="${{VENV:-$PWD/.venv}}"
{"module load cuda/11.8" if gpu else ""}
source "$VENV/bin/activate"
set -u
export PYTHONPATH="$PWD/src${{PYTHONPATH:+:$PYTHONPATH}}"
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
{"nvidia-smi" if gpu else ""}
# Python loads CACHE_DIR, RUN_ROOT, checkpoint and W&B settings from .env.
python -u -m finetune {arguments}
"""


def main() -> None:
    """Create missing jobs alongside the generator so each is easy to copy."""
    for name, arguments in JOBS.items():
        path = Path(__file__).with_name(f"{name}.lsf")
        if not path.exists():
            with path.open("x") as stream:
                stream.write(render(name, arguments))
            print(f"Created {path.name}")


if __name__ == "__main__":
    main()
