# Third-party source and acknowledgments

The upstream terms below apply to the respective portions of the code. The linked local license files include the upstream notices and permission terms. Keep them with redistributions.

| Upstream | Files in this repository | Upstream license |
| --- | --- | --- |
| [PatchTST, supervised implementation](https://github.com/yuqinie98/PatchTST/tree/main/PatchTST_supervised) | `src/models/PatchTST.py`, `src/layers/PatchTST_layers.py`, `src/layers/PatchTST_backbone.py`. The backbone adds final layer normalization. See also RevIN below. | [Apache-2.0](licenses/PatchTST-Apache-2.0.txt) |
| [RevIN](https://github.com/ts-kim/RevIN) via PatchTST | `src/layers/RevIN.py` uses the modified version distributed with [PatchTST](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/layers/RevIN.py). | [MIT (ETRI)](licenses/RevIN-MIT.txt); see also [PatchTST](licenses/PatchTST-Apache-2.0.txt) |
| [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | `src/models/iTransformer.py`, `src/layers/Embed.py`, `src/layers/SelfAttention_Family.py`, `src/layers/Transformer_EncDec.py`, `src/utils/masking.py`. Local changes include hooks for observing residual branch outputs. | [MIT (THUML, 2021)](licenses/THUML-2021-MIT.txt) |
| [iTransformer](https://github.com/thuml/iTransformer) | iTransformer model and shared layer implementations referenced above. | [MIT (THUML, 2022)](licenses/iTransformer-MIT.txt) |
| [Large-Time-Series-Model](https://github.com/thuml/Large-Time-Series-Model) | `src/models/Timer.py` and `src/models/TimerBackbone.py`, adapted for forecasting with the shared layers. | [MIT (THUML, 2021)](licenses/THUML-2021-MIT.txt) |

The LLMTime adapter in `src/models/LLMTime.py` and `src/utils/llmtime_utils.py` draws on the [LLMTime methodology](https://github.com/ngruver/llmtime). The [reference project's MIT notice](licenses/LLMTime-MIT.txt) is included for attribution. This is not a claim of identical behavior.

Third-party packages installed as dependencies, separately downloaded model weights and datasets have their own terms. This repository does not ship those weights or datasets.
