# MultiModal fusion model

## Description

This repository contains code and notebooks for training, fine-tuning, and hyperparameters tuning of a multimodal model for recognizing human emotions in video. The model uses information from three modalities: video, audio, and text. It can operate both in full-video recognition mode and in frame-by-frame mode.

## Installation

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   a. `conda` version:

   ```bash
   # create env
   conda create -n project_env python=PYTHON_VERSION

   # activate env
   conda activate project_env
   ```

   b. `venv` (`+pyenv`) version:

   ```bash
   # create env
   ~/.pyenv/versions/PYTHON_VERSION/bin/python3 -m venv project_env

   # alternatively, using default python version
   python3 -m venv project_env

   # activate env
   source project_env
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

## Useful Links:

[Models and reconstruction model weights](https://drive.google.com/drive/folders/1p9evk7a4VTViwdAF0Ykr35lyGtnQBH6f?usp=sharing)

[AffWild2 test set submissions](https://drive.google.com/drive/folders/1pMb748aHd8v47LauOKU7kJogSAkz4xof?usp=sharing)
