# TephritidPose benchmark code

Train and evaluate Unified, DAML and RegDA on the TephritidPose cross-species pose dataset. *Bactrocera correcta* and *Bactrocera dorsalis* supply source-domain pose labels. *Zeugodacus cucurbitae* supplies the target-domain training boxes and independent pose-labeled evaluation sets.

Dataset and software records are on Zenodo. [Dataset DOI](https://doi.org/10.5281/zenodo.24863168) · [Software DOI](https://doi.org/10.5281/zenodo.24867388) · [Source code on GitHub](https://github.com/raymkf/TephritidPose)

The software archive is a private draft during submission preparation. A reserved DOI resolves publicly once its record is published.

## Environment and inputs

The run environment used Linux x86-64, Python 3.8.20, PyTorch 2.1.2 and torchvision 0.16.2. Training requires one CUDA-visible NVIDIA GPU per process. Unified and DAML also evaluate on a GPU. The RegDA evaluation command runs on the CPU. Start in the source directory with a Python 3.8 environment active.

```sh
python -m pip install -r requirements.txt
```

Extract the dataset so that `TephritidPose_data/` contains `source_pose/`, `target_pose/`, `target_eval_video_split_v1/` and `metadata/`. The target training labels used by the benchmark are the 2,709 boxes in `target_pose/train/labels/`. The target validation and test sets contain 143 and 133 pose instances, respectively.

Place the initialization files in a separate `assets/` directory. The ResNet-101 weights are used by all training methods and by the Unified/DAML crop preparation and evaluation setup. Unified and DAML training also require the VGG and animal decoder weights. Download the ResNet weights from [PyTorch](https://download.pytorch.org/models/resnet101-cd907fc2.pth) and the two style-transfer weights from the [Unified authors' pretrained models](https://github.com/VisionLearningGroup/UDA_PoseEstimation#pretrained-models).

| Filename | SHA-256 for the file used in the benchmarks |
|---|---|
| `resnet101-cd907fc2.pth` | `cd907fc2a0de2292b2ba2b27d2216bc672d84632d1cf20058d01c0c03b5e020e` |
| `vgg_normalised.pth` | `804ca2835ecf7539f0cd2a7ac3c18ce81e6f8468969ae7117ac0c148d286bb4a` |
| `decoder_animal_0_1.pth.tar` | `cab248f7201b0a62fe5cc00f99354523dfdbccd10f9338967354b1f3305bcfcd` |

The software archive contains the training and evaluation code and its settings. To evaluate a checkpoint, use a trained model produced by the commands below or supply a compatible model file separately. The original five-seed checkpoints are outside this archive.

## Train one seed

The example assumes that the data and assets directories are next to the source directory. Use an empty directory for a new crop cache. The cache contains image crops and indices and can be reused across seeds.

```sh
export TEPHRITID_DATASET="$(cd ../TephritidPose_data && pwd)"
export TEPHRITID_ASSETS="$(cd ../assets && pwd)"
export TEPHRITID_CROP_CACHE="$PWD/../crop_cache"
export TEPHRITID_RUN_ROOT="$PWD/../training"
export CUDA_VISIBLE_DEVICES=0

python mean_teacher/scripts/prepare_data.py
python train_unified.py --kind preheat --mode formal --seed 0
python train_unified.py --kind adapt --mode formal --seed 0
python train_daml.py --kind adapt --mode formal --seed 0
python train_regda.py --mode formal --seed 0
```

Unified and DAML share the student checkpoint selected by source-validation PCK during 20,000 pretraining steps. Both then train for 15,000 adaptation steps. RegDA performs its own 35,000-step pretraining and 15,000-step adaptation. It reads the published data directly. Use seeds 0 through 4 to follow the paper's five-seed protocol.

## Evaluate trained checkpoints

Run the commands from the same source directory and choose new output directories. Unified and DAML evaluate the final teacher. RegDA uses the primary regression head of its final model.

```sh
for method in unified daml; do
  python evaluate.py --method "$method" --seed 0 --gpu 0 \
    --data-root "$TEPHRITID_DATASET" --cache-root "$TEPHRITID_CROP_CACHE" \
    --assets "$TEPHRITID_ASSETS" \
    --checkpoint "$TEPHRITID_RUN_ROOT/runs/seed0/$method/formal/final.pt" \
    --output "../evaluation/seed0/$method"
done

python evaluate.py --method regda --seed 0 \
  --data-root "$TEPHRITID_DATASET" --assets "$TEPHRITID_ASSETS" \
  --checkpoint "$TEPHRITID_RUN_ROOT/runs_corrected50k/seed0/regda/formal/final.pt" \
  --output ../evaluation/seed0/regda
```

For Unified and DAML, the output directory contains `points.json` for the per-keypoint PCK and `results/seed0_<method>_formal.json` for the grouped metrics. For RegDA, `val.json` and `test.json` contain both grouped and per-keypoint PCK. The JSON metrics use proportions.

## Reproduction evidence

An independent seed-0 training run obtained test all-keypoint PCK of 86.02% for Unified, 1.87% for DAML and 84.37% for RegDA. The paper's corresponding seed-0 values were 86.44%, 85.62% and 84.37%. The figures and tables use the original five seeds, including the DAML rerun selected for the paper. DAML's source-validation accuracy fell sharply during the independent adaptation run. The cause has yet to be established.

## Third-party sources and attribution

See [Third-party notices](THIRD_PARTY_NOTICES.md) for the upstream implementations and their component-specific terms.
