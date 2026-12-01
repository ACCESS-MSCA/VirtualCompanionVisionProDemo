# NVIDIA text and vision routing

Movio uses one NVIDIA Integrate endpoint and one NVIDIA key.

| Request | Model |
| --- | --- |
| Text planning, native tool proposals in V0.3, and final answers | `nvidia/nemotron-3.5-lightning-30b-a3b` |
| Frame inspection | `nvidia/nemotron-3.5-super-vl-120b-a12b` |

Movio uses native tool calls and validates them in Swift. The first Lightning request contains text and attachment metadata only. Swift uses Super VL for a separate, bounded image request when inspection is selected. Super VL receives the frozen image, focused question and specialist instructions. Lightning receives the resulting text evidence and writes the answer. A text-only evidence path uses zero Super VL requests.

The V0.3 Lightning request allows at most 4,096 generated tokens, with a 1,024-token reasoning budget. The vision tool disables thinking and requests at most 512 output tokens. Actual token use and service limits depend on the hosted endpoint. The app does not infer a quota saving from this routing alone.

See the [Lightning model page](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b), [Super VL model page](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b), [pipeline](PIPELINE.md), and [verification results](../Validation/RESULTS.md).
