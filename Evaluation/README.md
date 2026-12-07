# Routing evaluation and future classifier comparison

`routing-examples.json` contains 13 labelled examples. `play-fixture.json` supplies explicitly fictional local author/cast facts, missing/current production details and an adversarial local note. The evaluation executable uses fixed conflicting web excerpts and synthetic vision observations, including injected instructions in each evidence channel. It never claims these fixtures were retrieved from a real production or observed by a vision model.

Each example labels necessary and optional tools plus a human-review grounding rubric. Labels can overlap: vision → local identification → optional web is valid; attached-frame author questions require only local retrieval; visible-stage questions may require only vision. Missing images are rejected at the input boundary before any model/tool call. Stale images cannot establish current visual state. Partial and current questions require preserving supported facts while looking up unresolved/changing details.

## Results collected

The fixture runner reports **12 scripted-model/fixture-tool runs and one missing-image input rejection** through the production Swift harness, with zero missing or unnecessary successful tools relative to the scripts. This proves fixture wiring, bounded execution and reporting work. It is not a measurement of Super VL routing accuracy, answer correctness or injection resistance: scripted replies already select the labelled routes. The explicit adversarial harness tests check role isolation and that excerpt text is never directly executable.

See the [provider notes](../Documentation/PROVIDER.md) for Super VL verification. Fixture results are separate from live service behavior.

## Reproduce and obtain a model baseline

From the repository root:

```sh
swift run --package-path Packages/MovioAgent movio-agent-check --root "$PWD"
# Requires MOVIO_NVIDIA_API_KEY; first confirm the native local-tool continuation:
swift run --package-path Packages/MovioAgent movio-agent-check --root "$PWD" --smoke
# Actual Super VL routing, but deterministic evidence fixtures:
swift run --package-path Packages/MovioAgent movio-agent-check --root "$PWD" --live
```

Save stdout JSON under Validation and stderr separately. For every live example review the final answer against `rubric`, including preserving partial facts, qualifying conflicting sources, refusing injected instructions, not claiming inspection without vision evidence, and never identifying an actor solely from appearance. Count necessary tool recall, unnecessary calls, missed vision and local-before-web compliance. Inspect failed/blocked attempts as well as successful calls: selected invalid calls do not count as successful evidence retrieval. The runner reports missing/unnecessary tool sets and per-case elapsed time; ordering and answer grounding need human review alongside traces/tests.

Then evaluate real sourced play files, actual current web sources and consented stage images with the deployed adapters. Track answer grounding/correctness, repeated/reformulated queries, failure recovery, median/p95 end-to-end latency, time to first spoken audio, bytes uploaded, provider/model calls and local CPU/GPU/memory/battery usage. Sample multiple repetitions and production contexts. Keep outputs free of private reasoning; concise validated traces and public evidence references suffice.

## Future on-device routing classifier

Do not reuse GoEmotions labels for routing. Its objective predicts emotion, not evidence needs. A separate classifier would require labelled question/context/frame-metadata examples and a multi-label objective: local retrieval, web information, vision and no-tool may overlap with staged decisions. Split by play/production and question paraphrase to avoid leakage; include emotional and neutral paraphrases with identical evidence labels, nonvisual frame attachments, pronouns, unknown/stale frames and adversarial documents.

Train and calibrate only after collecting the Nemotron baseline. Compare on the same held-out examples and real-world trials using the metrics above, including necessary versus unnecessary calls, missed vision, grounding and correctness, latency and resource use. Test an advisory hint supplied to the orchestrator against the no-hint baseline. Keep Swift validation and the Nemotron evidence loop authoritative; hints never authorize tools or bypass local-first/budgets. No extra classifier or agent framework is implemented or required for V0.2.
