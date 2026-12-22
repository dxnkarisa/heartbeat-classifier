# Heartbeat Classifier

A 1D CNN that reads ECG recordings from the MIT-BIH Arrhythmia Database and flags
abnormal heartbeats (normal, supraventricular, ventricular, fusion).

## Setup
    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install -r requirements.txt

(`torch==2.2.2` and `numpy<2` are pinned because newer PyTorch has no Intel Mac builds.
On other machines you can drop the pins.)

## Run
    python download_mitdb.py     # fetch the 48 recordings (~100 MB)
    python step3_windows.py      # clean, window, normalise -> beats.npz

## Method
1. Load recordings with `wfdb`
2. Drop paced records and unusable annotations; cut a 180-sample window around each beat
3. Group labels into 4 classes (AAMI)
4. Train a 1D CNN; compare plain vs class-weighted loss
5. Evaluate recall per class (not just accuracy), using a patient-wise split

## Results
(Fill in after training: recall per class, plain vs weighted, patient split.)

## Data
MIT-BIH Arrhythmia Database, PhysioNet. Not included in this repo.
