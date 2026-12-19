# Cardiac MR segmentation of *Sus scrofa* with transfer learning

This repository supplements the publication [*Cardiac function in a large animal model of myocardial infarction at 7 T: deep learning based automatic segmentation increases reproducibility*](https://doi.org/10.1038/s41598-024-61417-4). It contains the code, training logs and evaluation results, and a ready-to-use model that segments the left ventricle and myocardium in 7T short-axis cine images of pigs.

The model is based on our network for human cardiac images ([cmr-seg-tl](https://github.com/chfc-cmi/cmr-seg-tl)), re-trained on porcine data.

- [Use the model](#use-the-model)
- [Repository content](#repository-content)
- [Get the data](#get-the-data)
- [Reproduce the analysis](#reproduce-the-analysis)
- [Citation](#citation)
- [License](#license)

## Use the model

Start Python with all requirements using [uv](https://docs.astral.sh/uv/getting-started/installation/). You do not need to clone this repository.

```bash
uv run --python 3.11 --with "torch==2.5.1" --with "torchvision==0.20.1" --with "fastai==2.7.18" --with "fastcore<1.8" --with "numpy<2" python
```

Then load the model with torch hub and predict. The weights (~190 MB) are downloaded on first use.

```python
import torch

model = torch.hub.load("chfc-cmi/cmr-seg-tl-sscrofa", "cmr_seg_sscrofa")
mask, _, probabilities = model.predict("path/to/image.png")
```

`model` is a [fastai Learner](https://docs.fast.ai/learner.html). `probabilities` is a tensor of shape 3x256x256 with the probability of each class. `mask` is a 256x256 tensor with the most likely class per pixel (use `mask.numpy()` to get a numpy array and `mask.show()` to plot it in a notebook):

| value | class |
|------:|-------|
| 0 | background |
| 1 | left ventricle (blood pool) |
| 2 | myocardium |

Things to know:

- **Geometry:** images that are not square are cropped to the central square, then scaled to 256x256. To overlay a mask on the original image, scale it to the shorter image side (nearest neighbour) and pad the longer side. `get_pred` in [preds2png.py](code/preds2png.py) does this.
- **Grey values:** results depend on how DICOM files are converted to images. The published predictions were made directly from DICOM files with [preds2png.py](code/preds2png.py), see [below](#predictions).
- **Versions:** newer versions of PyTorch or fastai may fail to load the model. It was tested with the versions above and with the original ones (Python 3.9, PyTorch 1.9.1, fastai 2.5.3).
- **Trust:** the model is a Python pickle file, which can execute code when loaded. Only load it from a source you trust.

You can also download the model file `dice_70_50-final.pkl` from the [releases page](https://github.com/chfc-cmi/cmr-seg-tl-sscrofa/releases). To open it with `load_learner` directly, first define the functions `label_func`, `acc_seg`, `diceComb`, `diceLV` and `diceMY` (empty ones are sufficient for prediction); [hubconf.py](hubconf.py) does this for you.

To re-train the model on your own images, follow the [re-training guide](https://github.com/chfc-cmi/cmr-seg-tl/blob/master/docs/re-training.md) of the human model and start from this model instead.

### Performance

Mean Dice scores for the 288 images of the test set:

| comparison | left ventricle | myocardium |
|------------|---------------:|-----------:|
| model vs. observer 1 | 0.87 | 0.83 |
| observer 1 vs. observer 2 | 0.86 | 0.82 |
| observer 1 vs. observer 1 (repeated) | 0.93 | 0.90 |

The publication reports slightly higher values for the model (0.88 and 0.84). They include 350 additional labelled images of other cardiac phases from two test scans (336 from `A15`, 14 from `A25`), which are not part of the public dataset. Images without a label in both segmentations count as a Dice score of 1.

## Repository content

| path | content |
|------|---------|
| [hubconf.py](hubconf.py) | torch hub entry point for the final model |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) | Python environment, managed with [uv](https://docs.astral.sh/uv/) |
| [code/](code) | training notebooks, prediction and evaluation scripts |
| [inputs/cmr-cine-sscrofa](https://github.com/chfc-cmi/cmr-cine-sscrofa) | images and manual labels (separate dataset, included as submodule) |
| [inputs/training/](inputs/training) | assignment of scans to training, validation and test set |
| inputs/models/ | pre-trained human model used as starting point |
| [model/](model) | training logs (`.csv`), exported models (`.pkl`) and checkpoints (`models/*.pth`) |
| [outputs/prediction/con/](outputs/prediction/con) | predicted contours for Medis QMass, raw and smoothed |
| [outputs/prediction/png/](outputs/prediction/png) | predicted masks for all cardiac phases |
| [outputs/prediction/comparison/](outputs/prediction/comparison) | per-image confusion matrices, Dice scores and Hausdorff distances |

In file names, `dice_70_50` is the final model (trained with Dice loss, 70 epochs frozen and 50 epochs unfrozen). `obs0_rep0` and `obs0_rep1` are the first and repeated segmentation by observer 1, `obs1_rep0` is the segmentation by observer 2.

This is a [DataLad](https://www.datalad.org/) dataset. Text files such as code, logs, tables and contours are part of a normal `git clone`. Large binary files are only links until their content is retrieved:

| files | available from |
|-------|----------------|
| images and manual labels | [Zenodo](https://doi.org/10.5281/zenodo.7684033) |
| pre-trained human model | `datalad get` (downloads from GitHub) |
| final model | `datalad get` or [GitHub release](https://github.com/chfc-cmi/cmr-seg-tl-sscrofa/releases) |
| other models, checkpoints, predicted masks | not publicly hosted, can be regenerated with the code |

## Get the data

The dataset contains end-systolic and end-diastolic images from 40 scans of 11 pigs (1060 images), as DICOM and PNG, with manual labels. It is described in its [own repository](https://github.com/chfc-cmi/cmr-cine-sscrofa) and archived at Zenodo under CC BY 4.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7684033.svg)](https://doi.org/10.5281/zenodo.7684033) (always leads to the latest version)

**Only the images and labels:** download `cmr-cine-sscrofa.zip` (1.8 GB) from [Zenodo](https://doi.org/10.5281/zenodo.7684033) and unpack it. The files are in `data/`.

**In place, to run the code in this repository:** you need [git-annex and DataLad](https://handbook.datalad.org/en/latest/intro/installation.html).

```bash
# clone this repository including the data repository (submodule)
git clone --recurse-submodules https://github.com/chfc-cmi/cmr-seg-tl-sscrofa
cd cmr-seg-tl-sscrofa

# get the images and labels (downloads the archive from Zenodo, 1.8 GB)
datalad get inputs/cmr-cine-sscrofa/data

# get the pre-trained human model (only needed for training)
datalad get inputs/models/kaggle-ukbb-base-fastai2.pkl

# get the final model (only needed for prediction)
datalad get model/dice_70_50-final.pkl
```

The first `datalad get` for the images and labels always downloads the whole archive, even for a single file. The archive is kept in the data repository. To free the space (~1.8 GB) after getting the files, run:

```bash
cd inputs/cmr-cine-sscrofa
git annex drop --key MD5E-s1830162454--ff56299e93b1dc0fd174d8d06ae22161.zip
datalad clean
cd ../..
```

## Reproduce the analysis

Run all commands from the root of the repository.

### Python environment

The Python environment is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/). This command installs Python 3.11 and all packages in the locked versions to `.venv` (~4 GB, includes GPU support on Linux):

```bash
uv sync
```

Use `uv run` to execute something in this environment, for example `uv run jupyter lab` to open the notebooks. They were saved with other kernel names, so select the kernel `Python 3 (ipykernel)`.

The publication used older versions (Python 3.9.7, PyTorch 1.9.1, fastai 2.5.3). The full list is in the [original conda environment](https://github.com/chfc-cmi/cmr-seg-tl-sscrofa/blob/1d8f915122ad5b1000d922c94ec8b41de84865c5/environment.yml), which can no longer be installed. With the uv environment, the final model reproduced the published masks exactly for the four scans we checked.

The notebooks `training_log.ipynb` and `compare_predictions.ipynb` use R with the packages tidyverse, cowplot and gridExtra, which are not part of the uv environment.

### Data split

Scans were split by animal, see [cmr-cine-sscrofa.sets.tsv](inputs/training/cmr-cine-sscrofa.sets.tsv):

| set | animals (infarct + sham) | images |
|-----|-------------------------:|-------:|
| training | 6 (4 + 2) | 560 |
| validation | 2 (1 + 1) | 212 |
| test | 3 (2 + 1) | 288 |

### Training

Training starts from the human model, a U-Net with ResNet34 backbone, and uses the labels `obs0_rep0`. A GPU is required in practice. Run the notebooks in this order:

1. [train_model.ipynb](code/train_model.ipynb): first model with cross-entropy loss (100 epochs frozen, 100 unfrozen).
2. [train_more_models.ipynb](code/train_more_models.ipynb): cross-entropy and Dice loss (50 epochs frozen, 50 unfrozen each). The executed copy with the original training log is [train_more_models.nbconvert.ipynb](code/train_more_models.nbconvert.ipynb).
3. [train_model_dice.ipynb](code/train_model_dice.ipynb): **final model**. Continues the frozen Dice loss training from step 2 until the validation score stops improving, then trains unfrozen from the best checkpoint.

The training logs are in [model/](model). They are cleaned with [clean_train_log.sh](code/clean_train_log.sh) and visualized in [training_log.ipynb](code/training_log.ipynb).

### Predictions

Predict a single scan (here `A23`) from its DICOM files with:

```bash
DATA=inputs/cmr-cine-sscrofa/data/raw
# masks as png
uv run python code/preds2png.py --id A23 --model model/dice_70_50-final.pkl --indir $DATA/images/A23 --outdir my_predictions/png
# contours for Medis QMass, using an existing con file as template
uv run python code/preds2con.py --id A23 --model model/dice_70_50-final.pkl --indir $DATA/images/A23 --outdir my_predictions/con --con $DATA/masks/obs0_rep0/A23.con
```

[make_predictions.sh](code/make_predictions.sh) contains the commands used for all scans. It overwrites the predictions in `outputs/`.

The predictions in this repository cover all cardiac phases, but the public dataset only contains end-systole and end-diastole. The scripts number the phases they find, so with the public data the frames are called `000` and `001` instead of, for example, `011` and `027`. Rename them before comparing them with the files in `outputs/` or the manual masks.

### Evaluation

```bash
# compare each pair of observers and model, results in outputs/prediction/comparison
uv run bash code/confusion_matrices.sh
uv run bash code/hausdorff.sh
```

Both scripts need the predicted masks in `outputs/prediction/png/dice_70_50`. The resulting tables are already included, so the following notebook can be used without them:

- [compare_predictions.ipynb](code/compare_predictions.ipynb): Dice scores, Hausdorff distances and figures

These notebooks show individual images and need the images and masks:

- [difference_image.ipynb](code/difference_image.ipynb): differences between prediction and manual label
- [venn.ipynb](code/venn.ipynb): overlap of both observers and the model

## Citation

If you use the code, model or data, please cite:

> Kollmann, A., Lohr, D., Ankenbrand, M.J., Bille, M., Terekhov, M., Hock, M., Elabyad, I., Baltes, S., Reiter, T., Schnitter, F., Bauer, W.R., Hofmann, U., Schreiber, L.M. Cardiac function in a large animal model of myocardial infarction at 7 T: deep learning based automatic segmentation increases reproducibility. Sci Rep 14, 11009 (2024). https://doi.org/10.1038/s41598-024-61417-4

```BibTeX
@article{Kollmann2024,
	author = {Kollmann, Alena and Lohr, David and Ankenbrand, Markus J. and Bille, Maya and Terekhov, Maxim and Hock, Michael and Elabyad, Ibrahim and Baltes, Steffen and Reiter, Theresa and Schnitter, Florian and Bauer, Wolfgang R. and Hofmann, Ulrich and Schreiber, Laura M.},
	title = {Cardiac function in a large animal model of myocardial infarction at 7 {T}: deep learning based automatic segmentation increases reproducibility},
	journal = {Scientific Reports},
	volume = {14},
	pages = {11009},
	year = {2024},
	doi = {10.1038/s41598-024-61417-4}
}
```

The human model this work builds on is described in:

> Ankenbrand, M.J., Lohr, D., Schlötelburg, W., Reiter, T., Wech, T., Schreiber, L.M. Deep learning-based cardiac cine segmentation: Transfer learning application to 7T ultrahigh-field MRI. Magn Reson Med 86, 2179–2191 (2021). https://doi.org/10.1002/mrm.28822

Please open an [issue](https://github.com/chfc-cmi/cmr-seg-tl-sscrofa/issues) if you encounter any problems.

## License

The content of this repository is available under the [MIT License](LICENSE). The images and manual labels are a separate dataset, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) at [Zenodo](https://doi.org/10.5281/zenodo.7684033).
