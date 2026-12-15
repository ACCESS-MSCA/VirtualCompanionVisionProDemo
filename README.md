# Movio — Virtual Companion for visionOS

Movio is a virtual companion for Apple Vision Pro that you can talk to while watching films, theatre and other performances. Ask it about what you're seeing, by voice or text, or show it an image, and it answers aloud in the mood you choose. Movio is a research prototype from the [ACCESS](https://cordis.europa.eu/project/id/101129865) project.

## Quick start

**Requirements.** A Mac with Xcode 26.6 or later, visionOS 26.1 or later, and an [NVIDIA API key](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b).

1. Clone the repository and open [VirtualCompanionVisionProDemo.xcodeproj](VirtualCompanionVisionProDemo.xcodeproj).
2. Select the **VirtualCompanionVisionProDemo** scheme and an **Apple Vision Pro** simulator or device, then press **⌘R**. Select a team under **Signing & Capabilities** for a physical device.
3. In Movio, open **Settings**, paste your NVIDIA API key, then select **Done**.
4. Attach a screenshot or enter an HTTPS image URL. Type a question or tap **Speak**. Leave the text field blank to ask Movio to describe the image.

## Features

| Feature | What it does | Powered by |
| --- | --- | --- |
| Conversation | Answers questions about films, theatre and performances | NVIDIA Nemotron Lightning |
| Play knowledge | Retrieves excerpts from the selected production file | Local Swift search |
| Web search | Looks up current or missing information when needed | Tavily API key required |
| Frame inspection | Examines the attached image when the answer depends on visible details | NVIDIA Nemotron Super VL |
| Voice input | Transcribes spoken questions | Apple Speech |
| Spoken answers | Reads the answer aloud | Local Kokoro, with Apple speech fallback |
| Mood | Suggests a tentative delivery mood from the text of the current prompt ([limits](#mood-estimation-limits)) | Local GoEmotions, with manual and neutral options |

## Configuration

### API keys

The **Settings** panel has secure fields for both keys. The NVIDIA key is required to send a question. The Tavily key is required to run the `search_web` tool. Without it, Movio can still use local play knowledge and inspect images, but cannot verify facts on the web. Both keys stay in memory for the app session. Use **Clear keys from this session** to remove them.

| Environment variable | Used for | Get a key |
| --- | --- | --- |
| `NVIDIA_API_KEY` or `MOVIO_NVIDIA_API_KEY` | Conversation and frame inspection | [NVIDIA](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b) |
| `MOVIO_TAVILY_API_KEY` | Required for web search | [Tavily](https://www.tavily.com/) |

Xcode can supply these variables under **Product › Scheme › Edit Scheme › Run › Arguments › Environment Variables**. Use an unshared scheme for credentials. The app does not load `.env` files automatically.

### Production knowledge and local models

The bundled [play file](Packages/MovioAgent/Sources/MovioAgent/Resources/play.json) is a sample. Replace it with sourced production information using the [knowledge file format](Documentation/KNOWLEDGE.md). Kokoro and GoEmotions run on the device after their assets are prepared. Switch off **Automatic mood estimation** in Settings or choose a manual mood from the **Mood** menu.

### Mood estimation limits

Automatic mood is a tentative guess from the words of the current prompt, not emotion tracking.

- **Text only.** GoEmotions reads the typed or transcribed prompt. Tone of voice, facial expression, gaze and the attached image are not used. FluidAudio's SenseVoice can score emotion from audio, but the app does not call it.
- **One turn at a time.** Each prompt is classified on its own, with no memory of earlier turns.
- **English only, short prompts.** Other languages, and prompts longer than 128 tokens, fall back to neutral.
- **Transcription errors carry over.** A misheard question is classified as transcribed.
- **Few moods, cautious thresholds.** The 28 GoEmotions labels are grouped into happy, sad, angry and anxious. Neutral is returned when the top score is below 0.65, when neutral scores higher, or when two moods are close. Crying is never inferred from text.

## Usage

Each turn requires an image. Ask about it directly, or ask a question that can be answered from local play knowledge. For example, “Who wrote this play?” can use the production file without sending the screenshot to NVIDIA. “What is visible on the left?” can request frame inspection. Use **Repeat last answer** to hear the latest reply again or **Stop** to interrupt.

The first use of **Speak** prompts for microphone and speech recognition permissions. Simulator speech recognition can be limited.

## Architecture

```text
Question + attached image
    → Swift harness and orchestrator
        → Nemotron Lightning receives text and frame metadata
        → Swift validates and runs the requested tools
            → Local play knowledge
            → Tavily search after local lookup
            → Super VL frame inspection when visual evidence is needed
            → Local GoEmotions once per prompt in automatic mode
        → Nemotron Lightning writes the final answer
    → Answer text + tentative user mood
```

See the [pipeline, system instructions and tool examples](Documentation/PIPELINE.md) and [provider notes](Documentation/PROVIDER.md). A screenshot is a still frame. Automatic frame capture from a stream is future work.

### Where your data goes

NVIDIA receives the question, recent text context, frame metadata and relevant tool evidence. The image goes to Super VL only if Swift approves frame inspection. Tavily receives a focused query when web search runs. An image URL is fetched from its host. Mood classification and speech synthesis run locally.

### Unity frontend

The [Unity bridge](VirtualCompanionVisionProDemo/UnityBridge.swift) contains the exported interface for the frontend integration. The standalone app uses its SwiftUI entry point.

## macOS command line

Set your NVIDIA key in your shell environment, then run:

```sh
swift run --package-path Packages/MovioCLI movio \
  --image /absolute/path/to/screenshot.png \
  --prompt "Who wrote this play?" \
  --knowledge Evaluation/play-fixture.json
```

The example knowledge file is fictional. Output is JSON with answer text, user mood, evidence and tool activity. Use `--demo` for a scripted offline check or `--help` for CLI options.

Add `--trace-jsonl /path/to/turns.jsonl` to append metadata to a separate file. The answer JSON stays on stdout. Its `turnID` matches `turn_id` in the trace and the ID shown in the app’s **Evidence and tool activity** panel. The trace records ordered tool activity, including executed tools, rejected proposals, cached results and retries. GoEmotions is counted separately from the evidence route. Trace files exclude credentials, prompts, transcripts, answers, tool arguments, reasoning, image pixels and audio.

## Benchmarking

From the repository root, build the CLI once and run the saved cases:

```sh
swift build --package-path Packages/MovioCLI
CLI=Packages/MovioCLI/.build/debug/movio
RUN_DIR="$(mktemp -d)"
python3 Scripts/benchmark.py --cli "$CLI" --repetitions 5 --output "$RUN_DIR/offline.jsonl"
```

Offline mode works without credentials. It runs the Swift harness against scripted model proposals and synthetic vision and web responses. The cases cover local play knowledge only, frame inspection only, local knowledge plus frame inspection with zero web calls, and web search after a local lookup. These timings measure the fixture workflow.

For hosted provider measurements, configure `NVIDIA_API_KEY` or `MOVIO_NVIDIA_API_KEY`, then run:

```sh
python3 Scripts/benchmark.py --cli "$CLI" --live --repetitions 5 --output "$RUN_DIR/live.jsonl"
```

Set `MOVIO_TAVILY_API_KEY` to include the web case in live mode. Each run prints per-case and overall sample counts, median and p95 end-to-end latency, failure rate, and actual tool-route counts. Route matches compare executed evidence tools with each case’s expected route. [Saved cases](Evaluation/Benchmark/cases.json) · [Example offline trace](Evaluation/Benchmark/example-trace.jsonl)

The macOS CLI measures typed turns. Use the visionOS app on Apple Vision Pro for microphone capture, transcript finalization, and Kokoro or Apple playback. In the Xcode Run scheme, set `MOVIO_TRACE_JSONL=1` to export accepted app turns to `Documents/movio-turns.jsonl` in the app container. [Metric definitions, trace schema, and device procedure](Documentation/BENCHMARK.md)

## Tests

Run the app tests with **⌘U** in Xcode. Run the harness tests with:

```sh
swift test --package-path Packages/MovioAgent
```

The [validation notes](Validation/RESULTS.md) describe the checks completed and the remaining headset and integration tests.

## License

Apache License 2.0, see `LICENSE`. External models, services and SDKs keep their own licenses and terms:

| Dependency | Source | License |
| --- | --- | --- |
| NVIDIA Nemotron 3.5 Lightning 30B A3B | [NVIDIA model card](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard) | [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) |
| NVIDIA Nemotron 3.5 Super VL 120B A12B | [NGC model card](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/nemotron-3.5-super-vl-120b-a12b/-/model-card) | [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) |
| Tavily | [Tavily](https://www.tavily.com/) | [Tavily Platform Terms of Service](https://www.tavily.com/terms) |
| Apple frameworks | Apple SDK: SwiftUI, Speech, AVFoundation and PhotosUI | [Xcode and Apple SDKs Agreement](https://developer.apple.com/support/terms/) |
| FluidAudio and Kokoro | [Runtime source and notices](Packages/FluidAudio/) | Apache-2.0 |
| GoEmotions Core ML model | [Pinned model assets](Packages/MovioVoiceRuntime/Sources/MovioVoiceRuntime/Resources/mood-manifest.json) | MIT |

## Acknowledgement

<img src="docs/eu-flag.svg" alt="EU emblem" height="60" align="left">

This work is part of the [ACCESS](https://cordis.europa.eu/project/id/101129865) project, which has received funding from the European Union's Horizon Europe research and innovation programme under the Marie Skłodowska-Curie grant agreement No 101129865.

Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.
