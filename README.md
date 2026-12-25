<div align="center">
  <h1>DreamTamer</h1>
  <h3>From Lucky Samples to Reliable Futures in Action Conditioned World Models</h3>
  <p>
    <a href="https://github.com/HaobroLi">Haobo Li</a><sup>1,2</sup> · <a href="https://zengyh1900.github.io/">Yanhong Zeng</a><sup>2,*</sup> · <a href="https://github.com/Loule0-0">Zeyu Lou</a><sup>3</sup> · <a href="https://oplisty.github.io/">ZePeng Lin</a><sup>4</sup><br>
    <a href="https://github.com/robbyant-research/DreamTamer">Haoran Qian</a><sup>5</sup> · <a href="https://gorgeous2002.github.io/">Qin Zhao</a><sup>6</sup> · <a href="https://zhxie0117.github.io/">Zhihao Xie</a><sup>5</sup> · <a href="https://shenyujun.github.io/">Yujun Shen</a><sup>2</sup> · <a href="https://zhipengzhang.cn/">Zhipeng Zhang</a><sup>1,*</sup>
  </p>
  <p>
    <sup>1</sup>Shanghai Jiao Tong University · <sup>2</sup>Ant Group · <sup>3</sup>NJU · <sup>4</sup>SCUT · <sup>5</sup>HUST · <sup>6</sup>ZJU<br>
    <sup>*</sup>Corresponding authors
  </p>
  <h3 align="center">
    <a href="https://arxiv.org/abs/2612.39173">📄 arXiv</a> |
    <a href="https://robbyant-research.github.io/DreamTamer-projpage/">🌐 Project Page</a> |
    <a href="https://huggingface.co/Robbyant-Research/DreamTamer">🤗 Checkpoints</a> |
    <a href="docs/visualizations.md">🎬 Visualizations</a> |
    <a href="#quick-start">🚀 Quick Start</a> |
    <a href="#citation">📝 Citation</a>
  </h3>
</div>

DreamTamer is an RL post-training framework for action-conditioned world models (Genie Envisioner, DreamDojo, and Ctrl-World) that improves reliability across sampling seeds for the same observations and robot actions.

<p align="center">
  <img src="docs/assets/teaser.png" alt="DreamTamer teaser" width="100%">
</p>

## Visualizations

Click any thumbnail to open the comparison video. See [docs/visualizations.md](docs/visualizations.md) for all backbones and additional rollout comparisons.

<p align="center">
  <a href="docs/assets/dreamtamer-teaser.mp4">
    <img src="docs/assets/dreamtamer-teaser.jpg" alt="DreamTamer Teaser Video (click to play)" width="100%">
  </a>
  <br>
  <sub><b>Overview Teaser Video</b> (click to play)</sub>
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <a href="docs/assets/videos/bottle.mp4"><img src="docs/assets/videos/bottle-poster.jpg" alt="Genie Envisioner: Keeping hold of the bottle" width="100%"></a><br>
      <sub><b>Genie Envisioner</b> · Holding a bottle</sub>
    </td>
    <td align="center" width="33%">
      <a href="docs/assets/videos/dreamdojo-three-cases.mp4"><img src="docs/assets/videos/dreamdojo-three-cases-poster.jpg" alt="DreamDojo: Gripper motion across contact tasks" width="100%"></a><br>
      <sub><b>DreamDojo</b> · Contact tasks</sub>
    </td>
    <td align="center" width="33%">
      <a href="docs/assets/videos/green-marker.mp4"><img src="docs/assets/videos/green-marker-poster.jpg" alt="Ctrl-World: Green marker into brown bowl" width="100%"></a><br>
      <sub><b>Ctrl-World</b> · Placing a marker</sub>
    </td>
  </tr>
</table>

<p align="right">
  <a href="docs/visualizations.md">More visualizations →</a>
</p>

## 🤗 Checkpoints

Released DreamTamer adapter checkpoints (trainable parameters only) on Hugging Face: [🤗 Robbyant-Research/DreamTamer](https://huggingface.co/Robbyant-Research/DreamTamer).

| Backbone | Base model | DreamTamer adapter |
|---|---|---|
| Genie Envisioner | [Genie Envisioner / GE-Sim](https://github.com/AgibotTech/Genie-Envisioner-V1) | [`genie/policy.pt`](https://huggingface.co/Robbyant-Research/DreamTamer/blob/main/genie/policy.pt) (220 MB) |
| DreamDojo AgiBot 2B | [NVIDIA DreamDojo](https://huggingface.co/nvidia/DreamDojo) | [`dreamdojo/policy.pt`](https://huggingface.co/Robbyant-Research/DreamTamer/blob/main/dreamdojo/policy.pt) (378 MB) |
| Ctrl-World | [Ctrl-World](https://github.com/Robert-gyj/Ctrl-World) | [`ctrlworld/policy.pt`](https://huggingface.co/Robbyant-Research/DreamTamer/blob/main/ctrlworld/policy.pt) (115 MB) |

```bash
hf download Robbyant-Research/DreamTamer --local-dir checkpoints/dreamtamer
```

## Quick Start

### 1. Environment

```bash
pip install -r requirements.txt
```

See [docs/setup.md](docs/setup.md) for CUDA dependencies, model weights, and dataset preparation.

### 2. Inference

```bash
export GENIE_CHECKPOINT_ROOT=/path/to/native_genie_checkpoints
python examples/genie/infer.py --case task_352_episode_659732_start_000665 \
  --checkpoint checkpoints/dreamtamer/genie/policy.pt --output outputs/genie_fridge
```

Bundled replay examples: [Genie Envisioner](examples/genie/README.md) · [DreamDojo](examples/dreamdojo/README.md) · [Ctrl-World](examples/ctrlworld/README.md).

### 3. Training & Evaluation

```bash
export TRAIN_MANIFEST="$PWD/local/genie_train.json"
export VAL_MANIFEST="$PWD/local/genie_eval.json"
torchrun --standalone --nproc_per_node=8 main.py --mode train \
  --config_file configs/rl/genie.yaml --output runs/genie
```

Documentation: [Training & Setup](docs/setup.md) · [Timestep Calibration](docs/calibration.md) · [Paper Evaluation](docs/paper-evaluation.md) · [FDCE Reward](docs/fdce.md) · [Dataset Splits](splits/README.md).

## Citation

```bibtex
@misc{li2026dreamtamerluckysamplesreliable,
  title={DreamTamer: From Lucky Samples to Reliable Futures in Action Conditioned World Models},
  author={Haobo Li and Yanhong Zeng and Zeyu Lou and ZePeng Lin and Haoran Qian and Qin Zhao and Zhihao Xie and Yujun Shen and Zhipeng Zhang},
  year={2026},
  eprint={2612.39173},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.39173},
}
```

## Acknowledgements

Our implementation is built upon the following open-source projects:

- [Genie Envisioner](https://github.com/AgibotTech/Genie-Envisioner-V1): Action-conditioned multi-view world model on AgiBot.
- [DreamDojo](https://github.com/NVIDIA/DreamDojo) (built on [NVIDIA Cosmos](https://github.com/nvidia-cosmos)): Action-conditioned foundation world model on AgiBot.
- [Ctrl-World](https://github.com/Robert-gyj/Ctrl-World): Controllable generative world model on DROID.
- [SAM 3](https://github.com/facebookresearch/sam3) & [CoWTracker](https://github.com/facebookresearch/cowtracker): Foreground segmentation and point tracking for the FDCE motion reward.

We thank the authors of these projects for making their code and models publicly available.

## License

DreamTamer-authored code is released under [MIT](LICENSE). External [NVIDIA Cosmos](https://github.com/nvidia-cosmos) and [DreamDojo](https://huggingface.co/nvidia/DreamDojo) weights are governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) (**Built on NVIDIA Cosmos**). Bundled upstream components retain their original licenses; see [THIRD_PARTY.md](THIRD_PARTY.md) and `LICENSES/`.
