<p align="center">
  <h2 align="center">Parabolic Positional Encoding: A Vision-Centric, Principled, Extrapolatable, and General Approach</h2>
  <p align="center">
    <a href="https://chrisohrstrom.github.io">Christoffer Koo Øhrstrøm</a><sup>1,2</sup>
    <a href="https://scholar.google.com/citations?user=Gq3RAk8AAAAJ">Rafael I. Cabral Muchacho</a><sup>3</sup>
    <a href="https://yifeidong0.github.io">Yifei Dong</a><sup>3</sup>
    <a href="https://www.linkedin.com/in/filippos-moumtzidellis-a37818184">Filippos Moumtzidellis</a><sup>1,2</sup>
    <a href="https://rgring.github.io">Ronja Güldenring</a><sup>1,2</sup>
    <a href="https://florianpokorny.com">Florian T. Pokorny</a><sup>3</sup>
    <a href="https://lanalpa.github.io/">Lazaros Nalpantidis</a><sup>1,2</sup>
  </p>
  <p align="center">
    <sup>1</sup>Technical University of Denmark &nbsp;&nbsp;
    <sup>2</sup>Pioneer Centre for Artificial Intelligence &nbsp;&nbsp;
    <sup>3</sup>KTH Royal Institute of Technology<br/>
    <b>NeurIPS 2026 Spotlight</b>
  </p>
  <p align="center">
    <a href="https://arxiv.org/abs/2602.01418"><img src="https://img.shields.io/badge/Paper-arXiv-lightblue"></a>
    <a href="https://chrisohrstrom.github.io/parabolic-position-encoding/"><img src="https://img.shields.io/badge/Project-Page-blue"></a>
  </p>
</p>


![Introduction figure.](static/intro.png)

This is the official repository for the NeurIPS 2026 Spotlight paper: [**Parabolic Positional Encoding: A Vision-Centric, Principled, Extrapolatable, and General Approach**](https://arxiv.org/abs/2602.01418).

See *pape/nn/positions/{pape_naive,pape_efficient,pape_ri}.py* if you are mainly interested in the code for PaPE and PaPE-RI. The rest of the code is related to the experiments in the paper. Note that pape_naive.py and pape_efficient.py give equivalent results, but the latter is significantly faster. We provide the naive version as well because it is simpler and can be a good starting point for *understanding* PaPE, but we recommend using pape_efficient.py in your code.

**Citation**

``` bibtex
@inproceedings{ohrstrom2026pape,
    author = {Øhrstrøm, Christoffer Koo and I. Cabral Muchacho, Rafael and Dong, Yifei and Moumtzidellis, Filippos and Güldenring, Ronja and T. Pokorny, Florian and Nalpantidis, Lazaros},
    title = {Parabolic Positional Encoding: A Vision-Centric, Principled, Extrapolatable, and General Approach},
    booktitle = {Advances in {{Neural Information Processing Systems}}},
    year = {2026}
}
```

## Getting Started

You will need [uv](https://docs.astral.sh/uv/), [Rust](https://rust-lang.org/), [Python](https://www.python.org), and [FFmpeg](https://ffmpeg.org/) to install the project.

We expect at least Python v3.12 and recommend installing it through uv.
The project has been tested with rustc v1.90.0 and FFmpeeg 6.1.1.

Run the install script to install the project in a new virtual environment.

``` sh
sh install.sh
```

You should also create these directories at the project root:

``` txt
datasets/
experiments/
```

Datasets must be placed in *datasets* (see [Download and Prepare Datasets](#download-and-prepare-datasets)).
Model checkpoints will automatically be placed in *experiments*.

We further log experiments (hyperparameters and learning curves) to [Weights & Biases](https://wandb.ai) and expect that your user has access to a project called "*parabolic-position-encoding*". Please create this project. You can change this in `pape/constants.py` if you want a different project name.

## Checkpoints

We provide checkpoints for models trained with PaPE. The checkpoints include the config and the weights of the model.

Download checkpoints [here](https://data.dtu.dk/articles/online_resource/Model_weights_for_Where_to_Attend_A_Principled_Vision-Centric_Position_Encoding_with_Parabolas_/32076279) or from [Hugging Face](https://huggingface.co/dtu-pcas/parabolic-positional-encoding).

Here is an example of how to load the ImageNet-1K checkpoint:

```py
import json
from pathlib import Path

import torch

from pape.configs import Config
from pape.nn.image_classifier import ImageClassifier

dataset = "imagenet1k"
checkpoint_dir = Path("checkpoints") / dataset
config_path = checkpoint_dir / "config.json"
config = Config.from_dict(json.loads(config_path.read_text()))
model = ImageClassifier(config)
state_dict = torch.load(checkpoint_dir / "model.pt")
model.load_state_dict(state_dict)
```

The other models can be loaded as above, but make sure to substitute `ImageClassifier` for the corresponding network of the respective dataset:

| Dataset     | Network                                    |
| ----------- | ------------------------------------------ |
| COCO        | `pape.nn.image_detector.ImageDetector`     |
| DvsGesture  | `pape.nn.event_classifier.EventClassifier` |
| GEN1        | `pape.nn.event_detector.EventDetector`     |
| ImageNet-1K | `pape.nn.image_classifier.ImageClassifier` |
| UCF101      | `pape.nn.video_classifier.VideoClassifier` |

## Training

All datasets use the same entrypoint: *train.py*.

For example, you can train an ImageNet1K model like this:

``` sh
uv run train.py imagenet --positional pape
```

This will create a new experiment with a random name. Use the `--name` flag to give the experiment a custom name. You will refer to this name later when evaluating the model.

``` sh
uv run train.py imagenet --positional pape --name ImageNet1K-PaPE
```

You can add the `--debug` flag to avoid saving checkpoints and turn off logging to Weights & Biases.

``` sh
uv run train.py imagenet --positional pape --debug
```

Use the `--help` flag to see all options and their defaults.

``` sh
uv run train.py imagenet --help
```

## Evaluation

Use *evaluate.py* to evaluate a model:

``` sh
uv run evaluate.py [name]
```

`[name]` refers to the name assigned in training.
The results are logged to Weights & Biases.

Evaluation defaults to use the validation split and the checkpoint that obtained the highest validation score during training. Use the `--split` and `--checkpoint` options to change this:

``` sh
uv run evaluate.py [name] --split test --checkpoint last
```

## Download and Prepare Datasets

Dataset-specific instructions follow below. Generally, the datasets shall be placed in a *datasets* directory at the root of the project, like this:

Datasets:
``` txt
datasets/
    - coco/
    - dvs_gesture/
    - gen1/
    - imagenet/
    - ucf_101/
```

### COCO
Download the COCO 2017 version from the official source, like this:

``` sh
mkdir datasets/coco
cd datasets/coco
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
wget http://images.cocodataset.org/annotations/image_info_test2017.zip
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/zips/test2017.zip
```

The contents should look like this after unzipping:

``` txt
datasets/
    - coco/
        - annotations/
        - test2017/
        - train2017/
        - val2017/
```

### DvsGesture

Download the dataset [here](https://ibm.ent.box.com/s/3hiq58ww1pbbjrinh367ykfdf60xsfm8/folder/50167556794).

The contents should look like this after unpacking:

``` txt
datasets/
    - dvs_gesture/
        - DvsGesture/
```

Preprocess the dataset:

``` sh
uv run preprocess.py dvsgesture
```

The preprocessed dataset is stored in *datasets/dvs_gesture-preprocessed/*.

### GEN1

Download the dataset [here](https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/).

The contents should look like this after unpacking:

``` txt
datasets/
    - gen1/
        - test/
        - train/
        - val/
```

Preprocess the dataset:

``` sh
uv run preprocess.py gen1
```

The preprocessed dataset is stored in *datasets/gen1-preprocessed/*.

### ImageNet

We use ImageNet1K.

Follow [this guide](https://towardsdatascience.com/downloading-and-using-the-imagenet-dataset-with-pytorch-f0908437c4be/) to download it from Kaggle.

The contents should look like this afterwards:

``` txt
datasets/
    - imagenet/
        - ILSVRC/
        - ILSVRC2012_val_labels.json
        - imagenet_class_index.json
        - LOC_sample_submission.csv
        - LOC_synset_mapping.txt
        - LOC_train_solution.csv
        - LOC_val_solution.csv
```

### UCF101

Download UCF-101 from [here](https://www.crcv.ucf.edu/research/data-sets/ucf101/). Download the dataset itself and the *action recognition* annotations. The downloads should be unpacked inside of *datasets/ucf_101*, such that it looks like this:

``` txt
datasets/
    - ucf_101/
        - UCF-101/
        - ucfTrainTestlist
```


## Acknowledgements

This repository uses code from the following projects:

* [Prophesee toolbox](https://github.com/prophesee-ai/prophesee-automotive-dataset-toolbox): For loading data from Prophesee datasets (GEN1).
* [Ultralytics](https://github.com/ultralytics/ultralytics): For the YOLOv10 object detection head.
* [Spiking Patches](https://github.com/DTU-PAS/spiking-patches): For tokenization of events from event cameras.
* [LookHere](https://github.com/GreenCUBIC/lookhere/tree/main): LookHere implementation.