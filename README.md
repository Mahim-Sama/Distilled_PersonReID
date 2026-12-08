# Self-Distilled Camera Tangent Fields for Person ReID

CSE 553 project. An adaptation of my proposal "Self-Distilled Action Tangent Fields for Latent World Models" to person re-identification.

| File | What it is |
|---|---|
| `METHOD.md` | The method in plain words, and how the proposal changed |
| `LITERATURE.md` | Literature table and the gap |
| `DECISIONS.md` | Log of every design fork |
| `RESULTS.md` | One-page results of the five methods, settings and caveats, and where the post-mid-term results are |
| `DEMO.md` | Walkthrough script for the mid-term, plus questions to ask and likely questions |
| `EDA.md`, `eda.py` | Dataset analysis (`python eda.py --features`; figures in `results/eda/`) |
| `reid/data.py` | Market-1501 loading, P x K batch sampler, augmentation |
| `reid/model.py` | CLIP encoder (partly frozen), EMA teacher, camera predictor |
| `reid/losses.py` | ID loss, triplet loss, camera tangent basis, weighted prediction loss |
| `reid/evaluate.py` | mAP and Rank-1/5/10, camera probe |
| `train.py` | Train and evaluate one method |
| `eval_canonical.py` | Camera-canonicalised evaluation of already-trained runs |
| `make_report.py` | Table of all runs and training curves |
| `visualize.py` | Query and top-5 retrieval pictures |
| `demo.py` | Under-a-minute live evaluation from saved checkpoints |
| `eval_cross.py` | Cross-domain test: Market-trained runs evaluated on MSMT17 |
| `run_rest.ps1` | Queue of the extra seeds and the λ sweeps on held-out training identities |
| `kaggle/` | Manual Kaggle GPU runs (`kgl.py`); see `kaggle/README_KAGGLE.md` |

## Moving to another computer

**Before leaving the old computer.** Git does not carry these (see `.gitignore`), so copy them to an external drive or cloud storage:

| What | Needed? |
|---|---|
| `results/` including `ckpt.pt` and `feats.npz` (several GB) | Yes. Otherwise the trained models are lost and `demo.py`, `visualize.py`, `eval_canonical.py` and `eval_cross.py` cannot use old runs |
| `kaggle/_staging/` | Only if it holds a run that is not in `results/` |
| `data/` | No, download it again |
| `.venv/` | No, and do not copy it: it does not work after being moved |

The simplest safe option is to copy the whole project folder except `.venv/` and `data/`. If you lack the storage, move the weights through Kaggle: see "Getting the weights onto another computer" in [kaggle/README_KAGGLE.md](kaggle/README_KAGGLE.md).

## 1. Environment

The original machine: Windows 11, Python 3.11.4, PyTorch 2.0.1 + CUDA 11.8, transformers 4.41.2, RTX 2050 (4 GB).

1. Install [Python 3.11](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads) and a current NVIDIA driver. A separate CUDA toolkit is not needed.
2. Get the project (clone it or copy the folder), then copy the backed-up `results/` into it.
3. In PowerShell, inside the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect: 2.0.1+cu118 True
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

4. For Kaggle (dataset download and GPU runs), create a new API token on kaggle.com under Settings, and save `kaggle.json` in `C:\Users\<you>\.kaggle\`. Never put it in the project folder.
5. Download the dataset (section 2), then run the code test at the end of section 3.

The CLIP weights (`openai/clip-vit-base-patch16`) download automatically on first use, so the first run needs internet.

Notes for a different machine:
- Run all commands from the project folder. Some documents show `Q:\NSU\CSE_553\Project`; use your own path.
- A different GPU or library version can change results slightly. Do not mix old and new runs in one comparison without checking: retrain `baseline` with seed 0 under a new name (`python train.py --method baseline --name baseline_check`) and compare it with `baseline_s0`.
- Without an NVIDIA GPU, use Kaggle for training (section 4).

## 2. Dataset

With `kaggle.json` in place, `python data/download.py` does this for you. To do it by hand, download Market-1501 (about 150 MB zip) from one of:
- the authors' page: https://zheng-lab-anu.github.io/Project/project_reid.html
- a Kaggle mirror: https://www.kaggle.com/datasets/pengcw1/market-1501

Unzip so that the folders are exactly:

```
Q:\NSU\CSE_553\Project\data\Market-1501-v15.09.15\
    bounding_box_train\    12,936 images
    bounding_box_test\     19,732 images
    query\                  3,368 images
```

Check it:

```
python -c "from reid import data; r='data/Market-1501-v15.09.15'; print([len(data.list_split(r,s)) for s in (data.TRAIN, data.QUERY, data.GALLERY)])"
```

Expected output: `[12936, 3368, 15913]`. The last number is smaller than 19,732 because junk images (ID -1) are dropped, as the benchmark requires.

## 3. Experiments

Each command trains one model, evaluates it on the full test set, and writes `results/<run>/`.

```
python train.py --method baseline    # CLIP ViT-B/16 + ID + triplet
python train.py --method jepa        # + cross-camera latent prediction with EMA teacher
python train.py --method tangent     # + camera tangent weighting (proposed method)
python train.py --method random      # control: same extra weight, random directions
python train.py --method invariant   # jepa + penalty on the retrieval feature lying in the camera subspace
python make_report.py                # results/summary.md, summary.csv, curves.png, seeds.md
.\run_rest.ps1                       # seeds 1-2 of baseline and jepa, then the lambda sweeps on held-out train identities
python visualize.py                  # results/vis/*.png
python demo.py                       # live mini-evaluation, under a minute
```

Default settings: 1500 iterations, batch 16 identities x 4 images, last 2 of 12 CLIP blocks trained, mixed precision, seed 0. `--lam-inv` (weight of the invariance penalty) defaults to 1.0 and is fixed in advance.

**Camera-canonicalised evaluation.** Every run with a predictor (all except baseline) is evaluated twice in `train.py`: once with the plain features, and once with each embedding replaced by `normalize(BNNeck(mean over the 6 cameras of g(z, c)))`. The second set is stored under `canon_*` keys in `metrics.json`. The predictor needs only the target camera, so no camera label of the test image is used. To add it to runs trained earlier, without retraining:

```
python eval_canonical.py --runs jepa_s0 tangent_s0 random_s0 invariant_s0
```

To choose a hyper-parameter without touching the test set, hold out training identities:

```
python train.py --method tangent --val-ids 100 --lam-t 0.1 --name tangent_val_lt0.1
```

**Cross-domain test.** Download MSMT17 (about 2.5 GB) so that `data/MSMT17/MSMT17_V1/` holds `list_query.txt`, `list_gallery.txt` and `test/`:

```
kaggle datasets download -d ouassimaazzouzi/msmt17 -p data/MSMT17 --unzip
python eval_cross.py --runs baseline_s0 jepa_s0     # results/<run>/metrics_msmt17.json, results/cross_msmt17.md
```

No retraining: the Market-trained checkpoint is scored on the MSMT17 test lists (11,659 queries, 82,161 gallery images), plain and canonicalised.

To test the code without the dataset:

```
python tests/make_fake_market.py data/fake
python train.py --method tangent --data data/fake --out results_fake --iters 30 --P 8
python make_report.py results_fake
```

## 4. Larger runs on a Kaggle GPU (optional, manual)

The laptop is the default. Kaggle is used only when you run these commands yourself; full guide in [kaggle/README_KAGGLE.md](kaggle/README_KAGGLE.md).

```
python kaggle/setup_code_dataset.py --create       # once: upload the code as a private dataset
python kaggle/kgl.py update-code -m "message"      # after code changes
python kaggle/kgl.py push --method tangent --unfreeze 12 --iters 6000 --name tangent_u12   # asks y/N
python kaggle/kgl.py status
python kaggle/kgl.py fetch                         # copies results/<run>/ here, never overwrites
python kaggle/kgl.py quota-note
```

Runs with `--unfreeze 12` are not comparable with laptop runs (`--unfreeze 2`). Run all five methods in the same setting before comparing methods there. Kaggle runs so far: a 30-iteration smoke job (`kaggle_smoke_u12`, a pipeline test whose numbers mean nothing), and `baseline_u12` and `jepa_u12` (all 12 blocks, 6,000 iterations, seed 0), pushed together with `python kaggle/kgl.py push --method baseline jepa --unfreeze 12 --iters 6000 --name u12`.

## 5. What each output file means

- `metrics.json`: mAP, Rank-1/5/10, camera-probe accuracy, all settings. For runs with a predictor, the same metrics for the camera-canonicalised features under `canon_*` keys.
- `log.csv`: losses every 20 iterations. `tangent_frac` is the share of the prediction error that lies in the camera-tangent subspace. `embed_tangent_frac` is the share of the retrieval feature's squared norm that lies in that subspace, mapped into BNNeck space (`nan` for baseline). Chance level for both is 5/768 = 0.0065.
- `ckpt.pt`: trained weights only (the frozen CLIP blocks are reloaded from the cache).
- `feats.npz`: test embeddings and rankings, so pictures and tables need no GPU.
