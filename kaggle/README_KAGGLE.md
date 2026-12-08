# Training on a Kaggle GPU (manual, on demand)

The laptop (RTX 2050, 4 GB) stays the default for development and smoke tests. Kaggle is used **only** when you run one of the commands below yourself. Nothing in the project submits a Kaggle job automatically.

## How it works

| Piece | Role |
|---|---|
| `kaggle/setup_code_dataset.py` | Copies `train.py`, `make_report.py`, `eval_cross.py` and `reid/*.py` (an explicit allowlist) into `kaggle/_staging/code/` and uploads them as the private dataset `mahfuzurmahimrahman/reid-code` |
| `kaggle/kernel/kernel-metadata.json` | The Kaggle script `mahfuzurmahimrahman/reid-train`: private, GPU on, internet on (to download CLIP), datasets `reid-code`, `pengcw1/market-1501` and `ouassimaazzouzi/msmt17` |
| `kaggle/kernel/run_on_kaggle.py` | Runs on Kaggle: prints GPU, torch and transformers versions and free GPU memory, finds the code and Market-1501, runs `train.py`, writes to `/kaggle/working/results/<run>/`. It uses Kaggle's preinstalled packages; `reid/model.py` works with transformers 4.x and 5.x |
| `kaggle/kernel/job.json` | Settings of the next job, written by `kgl.py push` |
| `kaggle/kgl.py` | The only command you use day to day: `push`, `status`, `fetch`, `update-code`, `quota-note` |

Kaggle uploads only the launcher file, not `job.json`, so `push` writes the job settings into a copy of the launcher in `kaggle/_staging/push/` and pushes that.

On Kaggle, Market-1501 (`pengcw1/market-1501`) is laid out as `Market-1501-v15.09.15/bounding_box_train`, `bounding_box_test`, `query`, the same as README section 2. The launcher searches `/kaggle/input` for the folder holding those three sub-folders, so it also works if Kaggle changes the mount point.

The GPU is a T4 (`--accelerator NvidiaTeslaT4`); Kaggle has retired the P100.

## One-time setup

Run in PowerShell, in `Q:\NSU\CSE_553\Project`:

```powershell
.\.venv\Scripts\Activate.ps1
kaggle --version                                  # the CLI must work; your kaggle.json stays in C:\Users\<you>\.kaggle
python kaggle/setup_code_dataset.py               # stage only: shows what would be uploaded
python kaggle/setup_code_dataset.py --create      # creates the PRIVATE dataset reid-code
kaggle datasets status mahfuzurmahimrahman/reid-code   # wait until it reports "ready" (a few minutes)
```

## Each run

```powershell
python kaggle/kgl.py quota-note                   # reminder: GPU hours are limited per week
python kaggle/kgl.py push --method tangent --unfreeze 12 --iters 6000 --name tangent_u12
#   shows the settings and asks [y/N]; only "y" pushes
python kaggle/kgl.py status                       # repeat until it says complete (or error)
python kaggle/kgl.py fetch                        # copies results/<run>/ into the project's results/
```

- Several methods in one push train one after another in a single session, which is the only way to queue them (the script has one slot, and `fetch` reads only its latest version): `python kaggle/kgl.py push --method baseline jepa --unfreeze 12 --iters 6000 --name u12` gives the runs `baseline_u12` and `jepa_u12`. A session can last 12 hours at most.
- Runs with **different** settings in one session need a plan file: `python kaggle/kgl.py push --plan kaggle/plans/finish.json`. Each run in the plan can set its own `iters`, `unfreeze` and `extra`, and `"msmt17": true` also scores it on MSMT17 at the end of the session (`metrics_msmt17.json` in the run folder). The format is described in `load_plan` in `kgl.py`.
- Pushing replaces the output of the previous session on Kaggle. Fetch a finished job before pushing the next one.
- After a fetch, rebuild the tables on the laptop: `python make_report.py` and `python eval_cross.py` (with no `--runs` it only rewrites `results/cross_msmt17.md`).
- `--extra "..."` passes more `train.py` flags, for example `--extra "--seed 1 --lam-inv 1.0"`. `--data`, `--out` and the push options cannot go in `--extra`.
- `fetch` never overwrites a finished run: if `results/<run>` already exists it refuses (a folder without `metrics.json` is an interrupted run and is replaced), and the downloaded copy stays in `kaggle/_staging/output/results/<run>/`.
- After any code change: `python kaggle/kgl.py update-code -m "what changed"`, then wait a few minutes before the next push. `push` warns you if the local code differs from the last upload made from this laptop.

## Getting the weights onto another computer

`ckpt.pt` and `feats.npz` are not in git. Kaggle can carry them instead of Google Drive. All commands run in PowerShell, in the project folder, with the venv active.

| Runs | Size | How to get them |
|---|---|---|
| `baseline_u12`, `jepa_u12` | about 1.4 GB | Already in the output of the `reid-train` script |
| `baseline_s0..s2`, `jepa_s0..s2`, `tangent_s0`, `random_s0`, `invariant_s0` | about 1.3 GB | Upload once as a private dataset (below) |
| `val_*` | about 0.8 GB | Skip. Only used to choose λ; their metrics are in git |
| `kaggle_smoke_u12` | about 0.7 GB | Skip. Pipeline test |

### On the old computer (once, before expiring the Kaggle token)

```powershell
$runs = "baseline_s0","baseline_s1","baseline_s2","jepa_s0","jepa_s1","jepa_s2","tangent_s0","random_s0","invariant_s0"
foreach ($r in $runs) { robocopy "results\$r" "kaggle\_staging\weights\$r" ckpt.pt feats.npz }
'{"title": "reid-weights", "id": "mahfuzurmahimrahman/reid-weights", "licenses": [{"name": "other"}]}' | Set-Content kaggle\_staging\weights\dataset-metadata.json
kaggle datasets create -p kaggle\_staging\weights --dir-mode zip   # private unless you add --public
kaggle datasets status mahfuzurmahimrahman/reid-weights            # wait for "ready"
kaggle datasets files mahfuzurmahimrahman/reid-weights
```

Before giving the computer away, test the download commands below and check that each run folder has its own `ckpt.pt`.

### On the new computer (after cloning and creating a new token)

```powershell
# The nine laptop runs
kaggle datasets download -d mahfuzurmahimrahman/reid-weights -p kaggle\_staging\weights_dl --unzip
robocopy kaggle\_staging\weights_dl results ckpt.pt feats.npz /S

# The two 12-block runs. Do this before pushing any new job, which replaces this output
kaggle kernels output mahfuzurmahimrahman/reid-train -p kaggle\_staging\output
robocopy kaggle\_staging\output\results results ckpt.pt feats.npz /S

python demo.py    # checks that baseline_s0 and tangent_s0 load
```

Use these commands rather than `kgl.py fetch`: `fetch` refuses run folders that already exist, and they do after cloning.

### If a checkpoint is missing: retrain it

Settings are saved under `args` in each `results/<run>/metrics.json`. Train into a separate folder so the recorded results are not overwritten, for example:

```powershell
python train.py --method jepa --seed 1 --name jepa_s1 --out results_retrain
```

For `val_*` runs add `--val-ids 100` and the λ value. Retrained numbers can differ slightly from the originals. `run_rest.ps1` skips any run that already has a `metrics.json`, so it will not retrain them.

## Fair comparisons

- Laptop runs train 2 CLIP blocks (`--unfreeze 2`, the default). Runs with `--unfreeze 12` are a different setting, and their numbers must not be compared with laptop runs. `push` prints a warning when `--unfreeze` is not 2.
- Run all five methods (`baseline`, `jepa`, `tangent`, `random`, `invariant`) with the same `--unfreeze`, `--iters` and seed before comparing them. Give the runs names that show the setting, for example `<method>_u12`.
- Hyper-parameters stay fixed (DECISIONS.md entry 7). Tuning only with `--extra "--val-ids 100"`.

## Notes

- Every run on Kaggle also evaluates on the full test set (plain and camera-canonicalised), which adds a few minutes even for a 30-iteration smoke test.
- With `--unfreeze 12`, `ckpt.pt` holds all 12 student blocks and their EMA copy: expect several hundred MB per run to download.
- `metrics.json` of a Kaggle run records the Kaggle data path. When using such a run on the laptop, pass the local path, for example `python eval_canonical.py --runs tangent_u12 --data data/Market-1501-v15.09.15`.
- Staged code, push copies and downloads live in `kaggle/_staging/`, which is ignored by git together with `kaggle.json` and `.kaggle/`.
