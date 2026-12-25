# Native source and notices

The project MIT license covers the DreamTamer-authored implementation. It does
not replace licenses on adapted or bundled upstream code, datasets or weights.
The aggregate distribution is not uniformly MIT. Genie Envisioner's native transformer, pipeline and geometry utilities are the
base of this tree. They are under `models/`, `utils/` and `models/genie/`. The native condition reader lives in `data/genie_condition.py`.
Ctrl-World is integrated in `models/ctrl_world/` and `data/droid_reader.py`. DreamDojo, SAM3 and CoWTracker are under `third_party/`.

| Bundle | Source / recorded revision | Scope and changes |
|---|---|---|
| DreamDojo | [NVIDIA DreamDojo](https://github.com/NVIDIA/DreamDojo/tree/02f119b759d5c7f84a399fdeea3c6e82e7ed6cff) (`02f119b759d5c7f84a399fdeea3c6e82e7ed6cff`) | Apache-2.0 source and notices. Cosmos inference, config registration, native solver and tokenizer support; optional LAM loading for measured actions. Supervised dataset paths are disabled in this inference adapter. Embedded Megatron configuration is serialized as plain values for OmegaConf compatibility. |
| Genie | Genie Envisioner / GE-Sim | Extracted condition reader, LoRA runtime, native model/geometry code and inference functions. See `LICENSES/Genie-LICENSE-NOTICE.txt` and per-file headers: the upstream notice identifies Apache-2.0 model/pipeline portions and CC BY-NC-SA 4.0 for other upstream material. |
| Ctrl-World | [Official Ctrl-World](https://github.com/Robert-gyj/Ctrl-World/tree/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d), commit `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d` | Direct import of the native UNet, SVD pipeline, action encoder, world model and control pipeline. The release extracts the used definitions and adjusts package imports. DreamTamer supplies the indexed DROID reader, RL adapter and metric loop. [Upstream MIT license](LICENSES/CtrlWorld-LICENSE.txt). |
| SAM3 | Meta, `e42678c3269e9625602beac6882e09b2d3614e88` | Model, vocabulary and tracking dependencies. The bundled SAM license applies. |
| CoWTracker | Meta CoWTracker | FAIR noncommercial research terms; nested VGGT and Depth Anything components retain their own notices. |

CUDA/Python libraries are installed separately; users obtain weights and source datasets under
their original terms. This repository does not grant rights to redistribute them.

## NVIDIA Cosmos and DreamDojo

**Built on NVIDIA Cosmos**

The bundled DreamDojo and Cosmos Predict2.5 source files retain their upstream
headers and [Apache 2.0 license](third_party/DreamDojo/LICENSE). Files that
differ from the linked public revision carry a modification notice.

The [Cosmos Predict2.5](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
and [DreamDojo](https://huggingface.co/nvidia/DreamDojo) weights are obtained
separately under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
Keep applicable guardrails in place or provide substantially similar replacements.
The model license also governs derivative models. Retain the Cosmos attribution
in related documentation when using Cosmos models or their outputs to train or
improve a model.

When distributing an NVIDIA model, include a copy of the applicable agreement
and the attribution in [NOTICE.txt](NOTICE.txt) with the weights. Check the
terms for each adapter or merged checkpoint before releasing it. The repository
license grants no rights to redistribute third-party model weights or datasets.
