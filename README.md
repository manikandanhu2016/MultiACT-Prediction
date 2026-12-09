# MultiACT

**A compact dual-stream transformer for multimodal trajectory prediction with calibrated uncertainty**

MultiACT predicts six possible 3 s futures, their probabilities and a per-step uncertainty
for every road user in a scene, from 2 s of observed motion and, when available, the HD map.
It has 2.3 M parameters and is trained on Argoverse 1.1. This repository contains the
model, training and evaluation code, the trained checkpoint, and the scripts behind every
result and figure of the paper.

![MultiACT architecture](docs/figures/architecture.png)

## Contents

- [Model](#model)
- [Results](#results)
- [Installation](#installation)
- [Data](#data)
- [Evaluate the released checkpoint](#evaluate-the-released-checkpoint)
- [Train](#train)
- [Real-world evaluation without a map](#real-world-evaluation-without-a-map)
- [Computational cost](#computational-cost)
- [Ablation and sensitivity analysis](#ablation-and-sensitivity-analysis)
- [Figures](#figures)
- [Repository layout](#repository-layout)

## Model

The whole model, with its loss, is one file: [`multiact/model.py`](multiact/model.py)
(PyTorch only).

1. **Instance-centric frames.** Every agent is encoded in its own frame (origin at its last
   observed position, x-axis along its heading) and every lane in its own frame (origin at the
   lane centroid, x-axis along the lane). Nothing depends on absolute coordinates, so the model
   is invariant to rotating or translating the scene.

   ![Coordinate representations](docs/figures/coordinate_frames.png)

2. **Agent stream.** Per-step positions and displacements in the agent frame pass through a
   2-layer temporal transformer; the last step plus a role embedding (AGENT, AV, OTHERS) is
   the agent token.
3. **Lane stream.** Each lane polyline (9 segments with 4 semantic flags) is encoded by a
   PointNet-style encoder into a lane token.
4. **Relative-pose fusion (×4).** Every token attends to its 16 nearest agents and 32 nearest
   lanes. Each neighbour enters with an edge feature of its position and heading in the
   receiving token's frame; the edges are updated in the first three layers.

   ![Relative-pose fusion layer](docs/figures/fusion_layer.png)

5. **Dual-stage decoder** in each agent's frame.
   - *Stage 1, proposal:* six mode queries attend to the agent's fused neighbourhood; a goal
     is predicted after the first layer and fed back; the proposal is a constant-velocity
     extrapolation plus a learned residual.
   - *Stage 2, refinement:* each proposal attends to the 8 lanes nearest to its positions at
     1 s, 2 s and 3 s; the output is the refined trajectory, the mode score and a standard
     deviation along and across the heading at each step (cumulative over time).
6. **Loss.** Smooth-L1 winner-takes-all on the proposals, the goals and the refined
   trajectories; cross-entropy of the mode scores; and a Gaussian-mixture negative
   log-likelihood (weight 0.1, ramped in over two epochs) with the means and probabilities
   detached, so it trains only the standard deviations.

## Results

Argoverse 1.1 **validation** set, focal agent, K = 6 (39,472 sequences). The released
checkpoint gives these numbers with `evaluate.py`; intervals are 95 % bootstrap intervals over
sequences.

| | Params | minADE@6 | minFDE@6 | MR@6 | brier-minFDE@6 |
|:--|--:|--:|--:|--:|--:|
| MultiACT | 2.3 M | 0.650 [0.644, 0.657] | 0.879 [0.868, 0.891] | 0.071 [0.068, 0.073] | 1.523 [1.512, 1.536] |
| MultiACT, calibrated probabilities | 2.3 M | 0.650 | 0.879 | 0.071 | 1.491 |

With K = 1 (most probable mode): minADE 1.257, minFDE 2.691, MR 0.450.

<p align="center"><img src="docs/figures/argoverse_qualitative.png" width="85%" alt="Argoverse qualitative results"></p>

**Real-world log, no HD map.** Applied without adaptation to an Autoware tracking log
(3,625 target windows from 359 tracks), with the six modes compared against a
constant-velocity extrapolation:

| Road users | Windows (tracks) | minFDE@6 (m) | MR@6 | Δ minFDE@6 vs constant velocity |
|:--|--:|--:|--:|:--|
| Moving vehicles | 208 (81) | 0.997 | 0.072 | −1.09 [−1.43, −0.75] |
| Moving two-wheelers | 144 (62) | 1.214 | 0.132 | −1.50 [−1.91, −1.10] |
| Moving pedestrians | 1,033 (102) | 0.440 | 0.004 | −0.12 [−0.17, −0.08] |
| All near-stationary | 2,240 (138) | 0.083 | 0.001 | −0.05 [−0.11, −0.02] |

**Cost** on an NVIDIA GeForce RTX 3060 (bfloat16, batch 1): 7.7 ms per Argoverse validation
scene end to end; 14.3 ms per frame of the real-world log, predicting every road user
present (16.9 on average). One full scene (32 agents, 160 lanes) is 7.9 GFLOPs.

## Installation

Tested with Python 3.8, PyTorch 2.4.1 and CUDA 11.8 on Ubuntu.

```bash
conda create -n multiact python=3.8 -y
conda activate multiact
# PyTorch for your CUDA version, e.g. CUDA 11.8:
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
# Argoverse 1 map API (preprocessing, drivable-area compliance, test submission, official check):
pip install git+https://github.com/argoai/argoverse-api.git
```

Check the installation (runs on the CPU in a few seconds):

```bash
python -m pytest tests -q
```

## Data

Download the Argoverse 1.1 motion-forecasting dataset and HD maps from the
[Argoverse website](https://www.argoverse.org/av1.html) and extract them into one folder:

```
/path/to/argoverse1/
├── train/data/*.csv
├── val/data/*.csv
├── test_obs/data/*.csv
└── map_files/
```

Set `data.root` in [`configs/multiact.yaml`](configs/multiact.yaml) to that folder (or pass
`--override data.root=/path/to/argoverse1` to every command). Then preprocess each split once:

```bash
python preprocess.py --config configs/multiact.yaml --split train
python preprocess.py --config configs/multiact.yaml --split val
python preprocess.py --config configs/multiact.yaml --split test
```

The cache goes to `<data.root>/multiact_cache` (about 4.3 GB train, 0.8 GB val, 1.6 GB test);
set `data.cache_root` to put it elsewhere.

## Evaluate the released checkpoint

`checkpoints/multiact_argoverse1.pt` holds the trained weights (exponential moving average,
decay 0.999, epoch 58 of 65, selected on validation brier-minFDE@6).

```bash
# validation metrics, post-hoc calibration, drivable-area compliance and 12 plots
python evaluate.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --split val --dac --visualize 12 --out-dir runs/eval

# test-set submission file (.h5) for the Argoverse leaderboard
python evaluate.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --split test --out-dir runs/eval
```

The validation run writes `metrics_val.json`, `calibration.json`, `coverage_val.csv`,
`reliability_val.png` and `predictions_val.npz`. To check the metrics with the official
Argoverse evaluation code:

```bash
python tools/official_check.py runs/eval/predictions_val.npz
```

All evaluations use bfloat16 mixed precision on the GPU (`eval.amp`); fp32 predictions differ
by at most 0.22 m.

## Train

```bash
python train.py --config configs/multiact.yaml --run-dir runs/multiact
```

Training takes 64 epochs with an effective batch of 64 (32 × 2 gradient-accumulation steps),
AdamW at 5e-4 with cosine decay, bfloat16 mixed precision and EMA weights. The best checkpoint
on validation brier-minFDE@6 is saved as `runs/multiact/best_model_checkpoint.pt`; resume with
`--resume runs/multiact/last.pt`. Any setting can be changed with `--override key=value`.

## Real-world evaluation without a map

The model can be run on any object-tracking log at 10 Hz given as a CSV with the columns
`timestamp, track_id, class, x, y, vx, vy, yaw` (extra columns are ignored; classes as in
Autoware: CAR, TRUCK, BUS, TRAILER, BICYCLE, PEDESTRIAN, ...). Each road user observed over a
full 5 s window is predicted in a scene of its own, with its nearest tracked neighbours, the
OTHERS role and no lanes; the tracker's later positions are the ground truth.

```bash
python tools/realworld_eval.py --csv tracking_output.csv \
    --ckpt checkpoints/multiact_argoverse1.pt --out-dir runs/realworld
python tools/realworld_paired.py runs/realworld/realworld_per_target.csv   # differences vs constant velocity
python tools/realworld_figure.py --csv tracking_output.csv \
    --ckpt checkpoints/multiact_argoverse1.pt --out runs/realworld/frames.png
```

`--target-role agent` gives every target the AGENT role instead; in Argoverse that role marks
one hand-picked moving vehicle per sequence, so the model then predicts motion even for parked
objects.

<p align="center"><img src="docs/figures/realworld.png" width="85%" alt="Real-world predictions without a map"></p>

## Computational cost

```bash
python tools/latency_benchmark.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --csv tracking_output.csv --out-dir runs/latency
```

It reports parameters and FLOPs, the latency of full synthetic scenes with and without lanes,
of real Argoverse validation scenes and of every frame of the real-world log, throughput for
batch sizes 1 to 64, peak GPU memory, in bfloat16 and fp32. It times the prediction model only.

## Ablation and sensitivity analysis

The ablation variants are trained with one reduced schedule (20 % of the training data,
10 epochs) and compared with the full model trained under the same schedule:

<p align="center"><img src="docs/figures/ablation_metrics.png" width="85%" alt="Ablation study"></p>

Sensitivity of the trained model, without retraining:

```bash
# probability temperature, calibration event and binning, miss-rate threshold (CPU, seconds)
python tools/sensitivity_posthoc.py runs/eval/predictions_val.npz --out-dir runs/sensitivity

# inference-only (GPU, about 1-2 min per pass): scale of the predicted standard deviations,
# observation noise and dropped frames, shorter histories, neighbours per token and lanes per anchor
python tools/sensitivity_inference.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --out-dir runs/sensitivity
```

The inference-only study never changes the ground-truth futures; noise and dropped frames are
drawn with a fixed seed. Results are written to `runs/sensitivity/*.csv`.

## Figures

The diagrams are Microsoft Visio drawings ([`docs/figures/visio/`](docs/figures/visio)),
written by the scripts in `tools/figures/visio/` (they also write an SVG copy).

| Figure | Script |
|:--|:--|
| Architecture, coordinate representations, fusion layer | `cd tools/figures/visio && python fig1_architecture.py && python fig2_frames.py && python fig3_fusion.py` |
| Ablation, calibration | `python tools/figures/result_charts.py --ablation-csv runs/abl/ablation_table.csv --predictions runs/eval/predictions_val.npz --metrics runs/eval/metrics_val.json --out-dir docs/figures` |
| Argoverse examples | `python tools/argoverse_qualitative.py --ckpt checkpoints/multiact_argoverse1.pt` |
| Real-world frames | `tools/realworld_figure.py`, above |

<p align="center"><img src="docs/figures/calibration.png" width="85%" alt="Calibration"></p>

`tools/bootstrap_compare.py` compares two evaluated models scene by scene with a paired
bootstrap.

## Repository layout

```
MultiACT/
├── multiact/
│   ├── model.py        # the complete model and loss (PyTorch only)
│   ├── data.py         # dataset, focal-frame transform, collate function
│   ├── scene.py        # Argoverse CSV + HD map -> fixed-size scene arrays
│   ├── metrics.py      # leaderboard metrics, calibration, coverage
│   ├── config.py       # YAML config with --override
│   └── utils.py        # seeding, map loading, checkpoint loading
├── configs/multiact.yaml
├── checkpoints/multiact_argoverse1.pt
├── preprocess.py  train.py  evaluate.py
├── tools/              # real-world evaluation, latency, sensitivity, figures, official check
├── tests/test_model.py
└── docs/figures/
```

## Citation

The citation will be added when the paper is published.

## Acknowledgements

Argoverse 1.1 is provided by Argo AI under the CC BY-NC-SA 4.0 licence; the released checkpoint
was trained on it.
