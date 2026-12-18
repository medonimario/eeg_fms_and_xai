"""Generate private, standalone DTU LSF jobs without overwriting local edits."""

from pathlib import Path

GPU_REQUEST = """#BSUB -q gpuv100
#BSUB -R "select[model==XeonGold6126]"
#BSUB -gpu "num=1:mode=exclusive_process"
"""

CPU_REQUEST = '#BSUB -R "select[model==XeonGold6226R]"\n'

REVE_COMMON = "--device cuda --amp --num-workers 4 --batch-size 16 --update-freq 16 --seed 0 --min-lr 1e-6"
REVE_FULL = f"--model reve --lr 3e-5 --weight-decay 0.05 {REVE_COMMON}"
JOBS = {
    "reve_smoke": f"train --fold 0 --epochs 2 --warmup-epochs 0 --smoke-windows-per-class 256 {REVE_FULL}",
    "reve_probe_cv": f"cv --model reve-probe --epochs 25 --warmup-epochs 0 --lr 1e-3 --weight-decay 0 {REVE_COMMON}",
    "reve_cv": f"cv --epochs 25 --warmup-epochs 5 {REVE_FULL}",
    "prepare": "prepare --dataset mg --contrast solo-coordination",
    "check": "check",
    "baseline_cv": "baseline --feature-mode bandpower --num-threads 4",
    "time_bandpower_cv": "baseline --feature-mode time-bandpower --num-threads 4",
    "smoke": (
        "train --model labram --fold 0 --epochs 1 --warmup-epochs 0 --batch-size 128 "
        "--update-freq 2 --smoke-windows-per-class 128 --device cuda --num-workers 4"
    ),
    "eegnet_cv": "cv --model eegnet --device cuda --num-workers 4",
    "labram_probe_cv": "cv --model labram-probe --device cuda --num-workers 4",
    "labram_cv": "cv --model labram --device cuda --num-workers 4",
    "labram_random_cv": "cv --model labram --initialization random --device cuda --num-workers 4",
}


def reve_setup(name: str) -> str:
    """Group all folds of one submission together and check assets before training."""
    return """export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m finetune.reve_assets --check
task=$(python - <<'PYTASK'
import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".env", override=False)
config = json.loads((Path(os.environ["CACHE_DIR"]).expanduser() / "cache.json").read_text())
print(config["dataset"] + "_" + config["contrast"].replace("-", "_"))
PYTASK
)
export WANDB_RUN_GROUP="${task}_JOBNAME_${LSB_JOBID:?Submit with bsub}"
echo "W&B group: $WANDB_RUN_GROUP"
""".replace("JOBNAME", name)


def render(name: str, arguments: str) -> str:
    """Use the original V100 and CPU allocations with an activated Python venv."""
    gpu = "--device cuda" in arguments
    hours = "01" if name == "check" else "16" if gpu else "04"
    return f"""#!/usr/bin/env bash
#BSUB -J {name}
#BSUB -o logs/{name}_%J.out
#BSUB -e logs/{name}_%J.err
#BSUB -n 4
{GPU_REQUEST if gpu else CPU_REQUEST}#BSUB -W {hours}:00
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
{reve_setup(name) if name.startswith("reve_") else ""}python -u -m finetune {arguments}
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
