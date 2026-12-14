# DTU LSF workflow

Use the repository root as the submission directory. Each job activates a Python venv and runs the same `python -m finetune` commands as the [local workflow](../../../README.md). The resource requests follow the earlier classification jobs. Actual queue availability, CUDA execution, memory and wall times still need a cluster smoke test.

## 1. Set up once on the cluster

Start in the cluster checkout with Python 3.11 available. The install targets Linux x86_64 with glibc 2.28 or newer. Install where package downloads are available.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-hpc.txt
python -m pip install -e . --no-deps
python -m pip check
python -m finetune --help
mkdir -p logs
cp -n .env.example .env
chmod 600 .env
```

The HPC requirements select matching Torch and TorchAudio 2.6.0 CUDA 11.8 wheels and share the application versions in the root requirements. If using a venv elsewhere, set `export VENV=/absolute/path/to/venv` before submission or edit the private LSF files. Activation uses `source "$VENV/bin/activate"`. No Conda is needed.

## 2. Transfer private inputs and jobs

1. Copy your complete classification cache to cluster storage, including all arrays, CSVs and `cache.json`. Training can read a copied cache without the original recordings. To prepare on the cluster instead, set the dataset paths as in the [methods guide](../README.md).
2. Copy the original `labram-base.pth` separately for pretrained runs. Set `LABRAM_CHECKPOINT` to its cluster location. The default is `models/labram-base.pth`.
3. Edit the **cluster** `.env`. Set `CACHE_DIR` to the active task directory and `RUN_ROOT` to writable results storage. Use absolute paths for shared storage. Choose `WANDB_MODE=disabled`, `offline` or `online`. Keep credentials only in the private environment.
4. Manually copy the desired local `src/finetune/hpc/*.lsf` files to the same folder on the cluster. Alternatively, generate missing defaults on either machine with `python src/finetune/hpc/make_jobs.py`. The generator leaves existing files untouched.

Git ignores `.env`, the LSF files, `.venv/`, `logs/`, `runs/`, `data/` and the model weights. After pulling code changes, reinstall the HPC requirements if they changed and manually refresh edited LSF files. Keep the checkout and active cache stable while jobs are queued or running. For multiple tasks in flight, set `export CACHE_DIR=/absolute/path/to/task` in each private script before the Python command so later edits to `.env` cannot switch the task.

## 3. Check one cache and one GPU run

LSF opens stdout and stderr before starting the script. Create `logs/` first. Submit each stage after the previous one finishes successfully.

```bash
mkdir -p logs
# Only if preparing from recordings on the cluster, with a NEW cache destination
bsub < src/finetune/hpc/prepare.lsf
```

The preparation job defaults to MirrorGame solo-coordination. For a different task, edit its last line using the [preparation arguments](../README.md#prepare-a-task) and set a matching new `CACHE_DIR`. Skip preparation for a transferred cache.

```bash
bsub < src/finetune/hpc/check.lsf
bjobs
```

Review the ten fold counts and both labels in `logs/check_<job-id>.out`. Then submit the one-epoch pretrained GPU check.

```bash
bsub < src/finetune/hpc/smoke.lsf
```

Check `logs/smoke_<job-id>.out` for the GPU, output directory and completed fold. Inspect `logs/smoke_<job-id>.err` and the saved `result.json`. A successful smoke run verifies the small batch only. Run one full fold with production settings to estimate resources before a ten-fold job.

## 4. Submit independent experiments

Choose the runs you want. Each command submits one job for ten sequential folds. The CPU jobs use four cores. GPU jobs request the earlier `gpuv100` queue, one exclusive GPU, four CPU cores and `cuda/11.8`. The default CV limits are four hours for the baselines and sixteen hours for neural runs. Adjust the private scripts if the requested hardware or time needs differ.

```bash
bsub < src/finetune/hpc/baseline_cv.lsf
bsub < src/finetune/hpc/time_bandpower_cv.lsf
bsub < src/finetune/hpc/eegnet_cv.lsf
bsub < src/finetune/hpc/labram_probe_cv.lsf
bsub < src/finetune/hpc/labram_cv.lsf
bsub < src/finetune/hpc/labram_random_cv.lsf
```

Each job prints the timestamped experiment directory. To name a run yourself, append `--output` with a **new** directory to its Python command. Override model defaults there too, for example with `--lr 0.0002 --seed 1`. The active settings are saved per fold even with W&B disabled.

For one fold, change `cv` to `train --fold 0` and append `--output runs/my_experiment/fold_0`. Keep the same experiment parent and options for folds 1–9. Use the [recovery and reporting instructions](../README.md#logs-recovery-and-figures) to summarize, plot or compare results. These commands work locally on copied result directories without access to the EEG files or a GPU.
