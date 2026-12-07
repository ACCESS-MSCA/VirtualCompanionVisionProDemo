# Movio validation

Checks completed on 1 December 2026 on an Apple Silicon Mac with the visionOS 26.5 SDK and simulator. Baseline: `v0.1`, commit `ec93019`.

| Check | Result |
| --- | --- |
| V0.2 target | Final split-model simulator app and tests compiled. The preceding revision also built for the device SDK |
| App test target | 40 test declarations reported, with five credential-gated live tests skipped |
| Swift harness | 26 tests passed, including one local classification per prompt, cached tool reads and rejection of model-supplied mood text |
| macOS CLI | Compiled and passed five offline entry-point scenarios |
| Local GoEmotions | Real Core ML assets classified one synthetic happy prompt, with one mood tool entry in the trace |
| Lightning tool continuation | Both live CLI turns used Lightning native tool proposals and completed after Swift returned the tool results |
| V0.2 local-knowledge CLI | Lightning returned the fixture author from local play evidence with zero vision calls |
| V0.2 image CLI | Swift invoked Super VL once on a generated red image. Lightning returned the correct color from the frame observations |

V0.2 CLI requests used synthetic fixtures. The live test with no prepared mood weights returned a neutral fallback and the reason. The local GoEmotions check used the existing model cache. Full GUI interactions in both versions, physical headset audio, Unity frontend integration and live Tavily routing on this branch remain unverified. Automatic stream capture is future work.

The legacy C export symbols were retained for the frontend integration. The unreachable immersive template was removed from the standalone application target.
