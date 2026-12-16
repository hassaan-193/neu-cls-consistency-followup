# Consistency under mild texture suppression: NEU-CLS

ResNet-50 classifier for six steel surface defects: crazing, inclusion, patches, pitted surface,
rolled-in scale, scratches.

| Cond. | Training loss |
|---|---|
| A | CE on clean images |
| B | ½[CE(x) + CE(T(x))], T = bilateral filter |
| C | B + λ·KL(p(x) ‖ p(T(x))), gradients through both |
| C2 | as C, clean prediction detached (diagnostic) |
| D | CE(x) + 12·JS over x and two AugMix views |

## Test-set results (mean of 3 seeds)

| Condition | Clean macro-F1 | Noise macro-F1 |
|---|---|---|
| A | 1.000 | 0.412 |
| B | 1.000 | 0.469 |
| C | 1.000 | 0.452 |
| C2 | 1.000 | 0.479 |
| D | 1.000 | 0.533 |

[`notebooks/results.ipynb`](notebooks/results.ipynb) shows all tables, plots and a demo with saved outputs, so it can be read without running anything.
To rerun it: `pip install notebook`, then `jupyter notebook notebooks/results.ipynb`.

## How to run and test (Windows PowerShell)

### 1. Install

Needs Python 3.13. No GPU is needed for testing.

```powershell
py -3.13 -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` first.
On Linux or macOS use `python3 -m venv .venv` and `source .venv/bin/activate`, and write paths with `/`.

### 2. Check the code

```powershell
pytest
```

Expected: `6 passed`. This needs no data and no model.

### 3. Add the data

The images are not included. NEU-CLS (1,800 grayscale 200×200 BMP files, 300 per class) is by
Kechen Song and Yunhui Yan, Northeastern University.

1. Open the [NEU surface defect database page](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm).
2. Download the **NEU-CLS** file ([Google Drive](https://drive.google.com/open?id=1NGlXT9sIaQpyxUoT6MLKm1Pr6x8oxOvc)
   or [Baidu Pan](https://pan.baidu.com/s/1l_RjTP7aTwr57ahcwelTpA)). Not NEU-DET or NEU-CLS-64.
3. Unpack and check it (accepts the `.rar`, a `.zip` or an unpacked folder):

```powershell
python -m neu.get_data $HOME\Downloads\NEU-CLS.rar
```

Expected: `1800 images verified`. The script compares every image with the checksums in
`manifests/images.csv`. On Linux, unpack the `.rar` first and pass the folder.

Please cite: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.

### 4. Add the trained models

The models are too large for the Git repository. Copy the run folders into `runs\`, so that each
folder has `best.pt` and `meta.json`, for example `runs\A_s42_91121ff2\best.pt`.
Do not rename the folders.

| Condition | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| A | `A_s42_91121ff2` | `A_s43_1cf59884` | `A_s44_f5e28c53` |
| B | `B_s42_d7aa99c6` | `B_s43_7ad72f24` | `B_s44_86b68c87` |
| C (λ=0.5) | `C_lam0.5_s42_77e9d32f` | `C_lam0.5_s43_95684a34` | `C_lam0.5_s44_6241a3ec` |
| C2 (λ=0.5) | `C2_lam0.5_s42_96634b99` | `C2_lam0.5_s43_7f730e1e` | `C2_lam0.5_s44_159743c7` |
| D | `D_s42_19b3c6eb` | `D_s43_a4b4a47a` | `D_s44_5c17ee5b` |

### 5. Test one image

```powershell
python -m neu.predict --image data\NEU-CLS\Cr_1.bmp --run runs\D_s42_19b3c6eb
```

It prints the six classes with their probabilities. File prefixes give the true class:
`Cr` crazing, `In` inclusion, `Pa` patches, `PS` pitted surface, `RS` rolled-in scale, `Sc` scratches.
For a fair check use images marked `test` in `manifests\split.csv`; the others were seen in training
or validation.

### 6. Reproduce the test-set results (needs all 15 models)

```powershell
python -m neu.predict
```
```powershell
python -m neu.evaluate
```

This is slow on a CPU. `evaluate` rewrites the tables in `results\`; small differences from the
GPU numbers are possible.

## Train again from scratch (GPU needed)

Install the CUDA build of torch from pytorch.org, move `results\` aside, then:

```powershell
python -m neu.run_all A
python -m neu.filter_select
python -m neu.run_all B C C2 D
python -m neu.select
python -m neu.predict
python -m neu.evaluate
python -m neu.figures
```

This is 27 runs of 30 epochs. `notebooks/kaggle_run.ipynb` runs the same steps on Kaggle.
The data split in `manifests/split.csv` is frozen; do not regenerate it.

## Upload to GitHub

Create an empty repository on github.com, then in this folder:

```powershell
git init -b main
```
```powershell
git add .
```
```powershell
git commit -m "NEU-CLS consistency project"
```
```powershell
git remote add origin https://github.com/USER/REPO.git
```
```powershell
git push -u origin main
```

`.gitignore` keeps the data, models and virtual environment out. To share the models, zip the
`runs` folder and attach it to a GitHub Release (limit 2 GB per file).

## Limitations

- All conditions reach 1.000 on clean test images, so clean accuracy cannot separate them.
- Noise results vary between seeds; the bootstrap intervals cover test-image sampling only.
- Research code for a controlled comparison, not a production inspection system.
