# CLIPNET

[![PyPI](https://img.shields.io/pypi/v/clipnet)](https://pypi.org/project/clipnet/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/clipnet?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/clipnet)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10408622.svg)](https://doi.org/10.5281/zenodo.10408622)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-adamyhe%2Fclipnet-yellow?logo=huggingface)](https://huggingface.co/adamyhe/clipnet)
[![Nature Genetics](https://img.shields.io/badge/Nature%20Genetics-10.1038%2Fs41588--026--02865--8-blue)](https://doi.org/10.1038/s41588-026-02865-8)

CLIPNET (Convolutionally Learned, Initiation-Predicting NETwork) is an ensembled convolutional neural network that predicts transcription initiation from DNA sequence at single nucleotide resolution. We describe CLIPNET in our [*Nature Genetics* paper](https://doi.org/10.1038/s41588-026-02865-8). This repository contains code for working with CLIPNET, namely for generating predictions and feature interpretations and performing *in silico* mutagenesis scans. To reproduce the figures in our paper, please see the [clipnet_paper GitHub repo](https://github.com/Danko-Lab/clipnet_paper/).

## Maintenance notice & PyTorch implementation

> [!NOTE]
> This TensorFlow repository is now in **maintenance mode**. Active development has moved to the PyTorch implementation in [PersonalBPNet](https://github.com/adamyhe/PersonalBPNet/), which provides both a port of the original CLIPNET TensorFlow weights to PyTorch and a from-scratch PyTorch reimplementation with a 2114 bp context length. We recommend using [PersonalBPNet](https://github.com/adamyhe/PersonalBPNet/) for new projects; the instructions below (including a [reproducible Apptainer container](#reproducible-apptainer-container)) are preserved for working with the reference TensorFlow implementation.

## CODE REFACTORING NOTICE

I have significantly altered the structure of this code base since its original release with the preprint. The new CLIPNET package should be significantly easier to use (`pip` installable, with clearer CLI and API). To access the code as it was prior to this refactoring, please check out the (unmaintained) [`deprecated`](https://github.com/Danko-Lab/clipnet/tree/deprecated) branch.

## Installation

Because CLIPNET depends on TensorFlow 2.14 (`tensorflow[and-cuda]>=2.14.0,<2.15.0`, whose `tensorrt==8.5.3.1` dependency only ships wheels up to Python 3.10), **Python 3.9 or 3.10 is required**.

### With `uv` (recommended)

[uv](https://docs.astral.sh/uv/) handles Python 3.10 provisioning and fast virtual environment setup automatically:

```bash
# Install directly as an isolated CLI tool (from GitHub or PyPI):
uv tool install --python 3.10 git+https://github.com/Danko-Lab/clipnet.git

# Or clone and install the exact locked environment:
git clone https://github.com/Danko-Lab/clipnet.git
cd clipnet
uv sync --frozen
uv run clipnet -h
```

### With conda/mamba + pip

```bash
mamba create -n clipnet -c conda-forge python=3.10
mamba activate clipnet
# From PyPI:
pip install clipnet
# Or from source:
pip install git+https://github.com/Danko-Lab/clipnet.git
```

You may need to configure your CUDA/cudatoolkit/cudnn paths to get GPU support working. See the [tensorflow documentation](https://www.tensorflow.org/install/gpu) for more information.

### Reproducible Apptainer container

A prebuilt archival `clipnet.sif` image (containing the exact locked Python 3.10 / TensorFlow 2.14 environment and all 9 pretrained model folds for offline reproducibility) is archived on [Zenodo](https://doi.org/10.5281/zenodo.10408622) alongside the model weights, or can be rebuilt directly from [`Apptainer.def`](Apptainer.def):

```bash
# Build the container from source (requires Apptainer on Linux / HPC):
apptainer build --fakeroot clipnet.sif Apptainer.def

# Run predictions on GPU (no model download needed at runtime):
apptainer run --nv clipnet.sif predict -f data/test.fa -o test_predictions.npz -v

# On WSL2, bind /usr/lib/wsl instead of --nv for GPU access:
apptainer run -B /usr/lib/wsl:/usr/lib/wsl clipnet.sif predict -f data/test.fa -o test_predictions.npz -v
```

## Download models

Pretrained CLIPNET models are hosted on [Hugging Face](https://huggingface.co/adamyhe/clipnet) and archived on [Zenodo](https://zenodo.org/doi/10.5281/zenodo.10408622).

### Automatic download (default)

Both the CLI and Python API will automatically download and cache the 9 pretrained model folds from [Hugging Face](https://huggingface.co/adamyhe/clipnet) when no local model path is provided (no extra dependencies required). Models are cached in `~/.cache/clipnet` by default (override with the `CLIPNET_CACHE_DIR` environment variable).

### Manual download

To download the models manually (for example, on an offline compute node), fetch them from Hugging Face:

```bash
# Using the Hugging Face CLI:
hf download adamyhe/clipnet --local-dir clipnet_models/

# Or directly with wget:
mkdir -p clipnet_models/
for fold in {1..9}; do
    wget https://huggingface.co/adamyhe/clipnet/resolve/main/fold_${fold}.h5 -P clipnet_models/
done
```

Alternatively, the weights are archived on [Zenodo](https://zenodo.org/doi/10.5281/zenodo.10408622):

```bash
mkdir -p clipnet_models/
for fold in {1..9}; do
    wget https://zenodo.org/records/10408623/files/fold_${fold}.h5 -P clipnet_models/
done
```

## Usage

### Input data

CLIPNET was trained on a [population-scale PRO-cap dataset](http://dx.doi.org/10.1038/s41467-020-19829-z) derived from human lymphoblastoid cell lines, matched with individualized genome sequences (1kGP). CLIPNET accepts 1000 bp sequences as input and imputes PRO-cap coverage (RPM) in the center 500 bp.

CLIPNET can either work on haploid reference sequences (e.g. hg38) or on individualized sequences (e.g. 1kGP). When constructing individualized sequences, we made two major simplifications: (1) We considered only SNPs and (2) we used unphased SNP genotypes.

We encode sequences using a "two-hot" encoding. That is, we encoded each individual nucleotide at a given position using a one-hot encoding scheme, then represented the unphased diploid sequence as the sum of the two one-hot encoded nucleotides at each position. The sequence "AYCR" (= A(C/T)C(A/G)), for example, would be encoded as: `[[2, 0, 0, 0], [0, 1, 0, 1], [0, 2, 0, 0], [1, 0, 1, 0]]`.

### Colab examples

Google Colab examples for analyzing and applying CLIPNET are available through the following links:

- [Basic tutorial](https://colab.research.google.com/drive/1ojhoKC5IjHjjxltZdAktSkuNFU0Wvjce?usp=sharing) illustrating how to generate predictions and attributions with the models.
- Variant effect prediction and interpretation (TODO)
- MPRA optimization/design (TODO)

### Command line interface

CLIPNET can be accessed via a CLI:

```bash
clipnet -h
```

#### Predictions

The `predict` command can be used to generate predictions:

```bash
clipnet predict -f data/test.fa -o data/test_predictions.npz -m clipnet_models/ -v
```

The `-m` flag is optional: omit it (or pass `-m adamyhe/clipnet`) to automatically download and cache the pretrained ensemble from Hugging Face. Alternatively, pass a path to a local directory containing model files (returns averaged predictions across all model replicates) or a specific `.h5`/`.hdf5` model file (returns predictions from that single model).

To input individualized sequences, heterozygous positions should be represented using the IUPAC ambiguity codes R (A/G), Y (C/T), S (C/G), W (A/T), K (G/T), M (A/C).

The output npz file will contain two arrays. The first output (`"arr_0"`, "profile") is a length 1000 vector (500 plus strand concatenated with 500 minus strand) representing the predicted base-resolution profile/shape of initiation. The second output (`"arr_0"`, "quantity") represents the total PRO-cap quantity on both strands.

To generate actual predicted tracks, the profile prediction should be rescaled by the quantity prediction. For example:

```python
import numpy as np

f = np.load("data/test_predictions.npz") 
profile = f["arr_0"]
quantity = f["arr_1"]
profile_scaled = (profile / np.sum(profile, axis=1)[:, None]) * quantity
```

#### Attributions

CLIPNET uses [DeepSHAP](https://shap.readthedocs.io/en/latest/generated/shap.DeepExplainer.html) to generate attributions. To generate DeepSHAP scores, use the `attribute` command. This script takes a fasta file containing 1000 bp records and outputs DeepSHAP attributions and optionally one-hot encoded sequences. Please note that both attribution and ohe are saved as length last for compatibility with [tfmodisco-lite](https://github.com/jmschrei/tfmodisco-lite/).

Two different attribution modes that can be set with `-a/--attribution_type`: `profile` and `quantity`. The `profile` mode calculates interpretations for the profile node of the model (using the profile metric proposed in BPNet), while the `quantity` mode calculates interpretations for the quantity node of the model.

```bash
clipnet attribute \
    -f data/test.fa.gz \
    -o data/test_quantity_shap.npz \
    -m clipnet_models/ \
    -a quantity \
    -v

# -c maybe needed to avoid precision errors.
```

Note that while CLIPNET accepts two-hot encoded sequences to accomodate heterozygous positions, attributions are much more interpretable when using a haploid/fully homozygous genome, so we recommend avoiding heterozygous positions for attributions. Also note that these are actual contribution scores, as opposed to hypothetical contribution scores. Specifically, non-reference nucleotides are set to zero. To return attribution scores for all nucleotides, use the `-y` flag.

#### Discovering epistatic motifs

`clipnet` supports epistasis analyses using [Deep Feature Interaction Maps (DFIM)](https://github.com/kundajelab/dfim). Please note that this is a custom reimplementation of DFIM using DeepSHAP as the attribution backend, as the original DFIM package is unmaintained and difficult to install. DFIM scores can be calculated for a given fasta file using the `epistasis` command:

```bash
clipnet epistasis \
    -f data/test.fa \
    -o data/test_dfim_profile.npz \
    -m clipnet_models/ \
    -s 250 -e 750 \
    -a profile \
    -v
```

Please note DFIM scores don't properly account for things like global epistasis/nonlinearity, which can cause misleading interpretations. For a more robust (but time-consuming) method for estimating interaction effects, see [SQUID](https://github.com/evanseitz/squid-nn).

#### Genomic *in silico* mutagenesis scans

To generate genomic *in silico* mutagenesis scans, use the `ism_shuffle` script. This script takes a fasta file containing 1000 bp records and outputs an npz file containing the ISM shuffle results (`corr_ism_shuffle` and `logfc_ism_shuffle`) for each record. For example:

```bash
clipnet ism_shuffle -f data/test.fa -o data/test_ism.npz -m clipnet_models/ -v
```

### API usage

CLIPNET models can be directly loaded as follows. Individual models can simply be loaded using tensorflow:

```python
import tensorflow as tf

nn = tf.keras.models.load_model("clipnet_models/fold_1.h5", compile=False)
```

The model ensemble is constructed by averaging track and quantity outputs across all 9 model folds. To make this easy, we've provided a simple API in the `clipnet.clipnet.CLIPNET` class for doing this. Moreover, to make reading fasta files into the correct format easier, we've provided the helper function `clipnet.utils.get_twohot_fasta_sequences`. For example:

```python
from clipnet.clipnet import CLIPNET
from clipnet.utils import get_twohot_fasta_sequences

nn = CLIPNET()
# Auto-fetches pretrained weights from Hugging Face (or pass a local dir, e.g. "clipnet_models/")
ensemble = nn.construct_ensemble()
seqs = get_twohot_fasta_sequences("data/test.fa")

predictions = ensemble.predict(seqs)
```

## Citation

If you use CLIPNET in your research, please cite:

> He, A. Y. & Danko, C. G. Dissection of core promoter syntax through single-nucleotide-resolution modeling of transcription initiation. *Nature Genetics* (2026). https://doi.org/10.1038/s41588-026-02865-8

```bibtex
@article{He2026-CLIPNET,
  title={Dissection of core promoter syntax through single-nucleotide-resolution modeling of transcription initiation},
  author={He, Adam Y. and Danko, Charles G.},
  journal={Nature Genetics},
  year={2026},
  doi={10.1038/s41588-026-02865-8}
}
```
