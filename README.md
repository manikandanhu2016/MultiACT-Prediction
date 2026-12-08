# MultiACT

**A compact dual-stream transformer for multimodal trajectory prediction with calibrated uncertainty**

MultiACT predicts six possible 3 s futures, their probabilities and a per-step uncertainty
for every road user in a scene, from 2 s of observed motion and, when available, the HD map.
It has 2.3 M parameters and is trained on Argoverse 1.1.

![MultiACT architecture](docs/figures/architecture.png)

The whole model, with its loss, is one file: [`multiact/model.py`](multiact/model.py)
(PyTorch only).

## Getting Started

Tested with Python 3.8, PyTorch 2.4.1 and CUDA 11.8 on Ubuntu.

```bash
conda create -n multiact python=3.8 -y
conda activate multiact
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install git+https://github.com/argoai/argoverse-api.git
python -m pytest tests -q        # quick check on the CPU
```

Download the [Argoverse 1.1](https://www.argoverse.org/av1.html) motion-forecasting dataset
and HD maps and extract them into one folder:

```
/path/to/argoverse1/
├── train/data/*.csv
├── val/data/*.csv
├── test_obs/data/*.csv
└── map_files/
```

Set `data.root` in [`configs/multiact.yaml`](configs/multiact.yaml) to that folder, then
preprocess each split once:

```bash
python preprocess.py --config configs/multiact.yaml --split train
python preprocess.py --config configs/multiact.yaml --split val
python preprocess.py --config configs/multiact.yaml --split test
```

## Training

```bash
python train.py --config configs/multiact.yaml --run-dir runs/multiact
```

64 epochs, effective batch 64, AdamW with cosine decay, bfloat16 mixed precision, EMA weights.
The best checkpoint on validation brier-minFDE@6 is saved as
`runs/multiact/best_model_checkpoint.pt`.

## Evaluation

```bash
# validation metrics
python evaluate.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --split val --out-dir runs/eval

# test-set submission file for the Argoverse leaderboard
python evaluate.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --split test --out-dir runs/eval
```

## Pretrained Model

[`checkpoints/multiact_argoverse1.pt`](checkpoints/multiact_argoverse1.pt) (9.4 MB):
EMA weights, selected on validation brier-minFDE@6.

## Results

Argoverse 1.1 validation set, focal agent:

| Model | Params | minADE@6 | minFDE@6 | MR@6 | brier-minFDE@6 | minADE@1 | minFDE@1 | MR@1 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| MultiACT | 2.3 M | 0.650 | 0.879 | 0.071 | 1.523 | 1.258 | 2.694 | 0.450 |

![Qualitative results](docs/figures/argoverse_qualitative.png)

Calibration, real-world results without an HD map and runtime are reported in the paper.

## Additional Tools

| Script | Purpose |
|:--|:--|
| `tools/realworld_eval.py`, `tools/realworld_paired.py` | Evaluate on an object-tracking log (CSV: `timestamp, track_id, class, x, y, vx, vy, yaw`) without a map, and compare with constant velocity |
| `tools/latency_benchmark.py` | Parameters, FLOPs, latency and throughput of the prediction model |
| `tools/official_check.py` | Recompute the metrics with the official Argoverse evaluation code |
| `tools/bootstrap_compare.py` | Paired bootstrap comparison of two evaluated models |
| `tools/argoverse_qualitative.py`, `tools/realworld_figure.py`, `tools/figures/` | Figures of the paper |

## Citation

The citation will be added when the paper is published.

## Acknowledgements

Argoverse 1.1 is provided by Argo AI under the CC BY-NC-SA 4.0 licence; the released checkpoint
was trained on it.
