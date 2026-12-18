# DTU LSF workflow

Use the repository root as the submission directory. Each job activates a Python venv and runs the same `python -m finetune` commands as the [local workflow](../../../README.md). The resource requests follow the earlier classification jobs. Actual queue availability, CUDA execution, memory and wall times still need a cluster smoke test.

For the three additional REVE jobs, follow the [REVE cluster guide](../REVE.md). Keep active checkouts unchanged until all folds finish.

## 1. Set up once on the cluster

Start in the cluster checkout with Python 3.11 available. The install targets Linux x86_64 with glibc 2.28 or newer. Install where package downloads are available.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-hpc.txt
python -m pip install -e . --no-deps
python -m pip check
python -c 'import platformdirs, wandb; print("W&B", wandb.__version__, "platformdirs", platformdirs.__version__)'
python -m finetune --help
mkdir -p logs
cp -n .env.example .env
chmod 600 .env
```

The cache check does not import W&B. If the import above reports a missing `platformdirs`, run `python -m pip install platformdirs==4.14.10` in the active venv, then repeat the dependency and import checks. If other dependencies are missing, rerun `python -m pip install -r requirements-hpc.txt` with dependency resolution enabled. Use `bsub <` with your job file to test connectivity on a compute node. Running a job file with Bash executes it on the current host.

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

Check `logs/smoke_<job-id>.out` for the V100 and its memory, the experiment path and a completed fold 0. Check stderr for a traceback, CUDA memory failures or W&B errors. The smoke job uses the production batch of 128 and two accumulation steps on a subset. Its scores have no performance interpretation. A 6126 node may have 16 or 32 GB V100s. If 16 GB fails, change the CPU selector to `XeonGold6142` or `XeonGold6242` on the affected jobs for the 32 GB nodes listed by DTU, then repeat the smoke test.

## 4. Run the GPU experiments in order

Use the six private scripts from the GPU ZIP for the job-specific W&B grouping, optional pilot and matched random control. The generator provides basic CLI defaults and preserves existing private scripts. Use the same cache and checkout throughout. Completed CPU baselines need no rerun.

All GPU jobs request the `gpuv100` queue, `select[model==XeonGold6126]`, one exclusive-process GPU, four cores, 10 GB of host memory per slot and a single host. The 16-hour limit covers the entire job. Each CV submission runs folds 0–9 sequentially. Budget about 96 minutes per fold including overhead, and check elapsed time after fold 0.

| Order | Submit from the repository root | Verify in the log and fold config |
|---|---|---|
| 1 | `bsub < src/finetune/hpc/smoke.lsf` | One epoch, finite loss, fold 0 saved, W&B connected |
| 2 | `bsub < src/finetune/hpc/eegnet_cv.lsf` | Scratch EEGNet, 100 epochs per fold, batch 64, no checkpoint hash |
| 3 | `bsub < src/finetune/hpc/labram_probe_cv.lsf` | 10 epochs, pretrained hash, 201 trainable parameters |
| 4 | `bsub < src/finetune/hpc/labram_cv.lsf` | 10 epochs, all parameters trainable, effective batch 256, peak LR 1e-4 for MG or 5e-4 for FG and Circling |
| 5 | `bsub < src/finetune/hpc/labram_random_cv.lsf` | Same schedule and peak LR as step 4, random initialization, null checkpoint hash |

For every CV job, inspect `logs/<job>_<job-id>.out` and `.err`. The output prints the experiment directory. Expect ten finished runs in one W&B group, ten data rows in `fold_metrics.csv` and a final `summary.json`. Use the [recovery and reporting instructions](../README.md#logs-recovery-and-figures) if a job stops early. Compare all six completed experiment directories, including the two CPU baselines, with [the comparison command](../../../README.md#5-read-and-compare-results).

### Optional pilot before step 2 or 3

For fixed settings, skip this job. To explore two rates on fold 0, submit `SWEEP_MODEL=eegnet bsub < src/finetune/hpc/mini_sweep.lsf` or substitute `labram-probe`. Read `pilot.json` and use only validation balanced accuracy. Set `lr=` in the corresponding CV script before submission. The pilot logs test diagnostics too. Avoid using these for selection and disclose any pilot tuning because its validation participants reappear in the subsequent CV evaluation.
