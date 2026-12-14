# Movio Agentic turn tracing and benchmark

## Run the experiment on macOS

Use the repository root and Xcode with Swift 6.2 or newer. Build once so compilation stays outside the experiment.

```sh
swift build --package-path Packages/MovioCLI
CLI=Packages/MovioCLI/.build/debug/movio
python3 Scripts/benchmark.py --cli "$CLI" --repetitions 10 --output offline.jsonl
```

The runner launches a fresh CLI process for each sample, in manifest order for every repetition. It disables automatic mood so the evidence routes are directly comparable. Offline mode uses deterministic model proposals and synthetic vision and web responses. Swift still loads and prepares the sample image, validates proposals, searches the local index and invokes the selected tool handlers. Offline timings measure this fixture path. They do not measure hosted inference, network transfer or answer quality.

[The case manifest](../Evaluation/Benchmark/cases.json) contains the prompts, expected tools and fixture routes. The image is a synthetic blue square and the local programme is fictional.

| Case | Expected executed evidence tools |
| --- | --- |
| Local only | `search_play_knowledge` |
| Vision only | `inspect_current_frame` |
| Local and vision | `search_play_knowledge`, `inspect_current_frame` |
| Web after local lookup | `search_play_knowledge`, `search_web` |

For live measurements, set `NVIDIA_API_KEY` or `MOVIO_NVIDIA_API_KEY` in the operator’s shell. Set `MOVIO_TAVILY_API_KEY` to include the web case. Without Tavily credentials the runner reports that case as skipped. Live Lightning chooses its own proposals, so use the route match count to compare actual execution with the manifest.

```sh
python3 Scripts/benchmark.py --cli "$CLI" --live --repetitions 10 --output live.jsonl
```

Use `--case` repeatedly to select case IDs or `--cases` to supply a different manifest. Relative image and knowledge paths resolve beside the manifest. Each run creates a new file, labels rows as `offline` or `live`, and prints a summary to stdout. The runner reports per-case and overall sample counts, median and nearest-rank p95 of successful `end_to_end_ms` observations, failure rate, exact executed-tool-set matches, and counts by actual route. Exhausted turns and process failures count as failures. A route mismatch is tracked independently of completion. Empty latency samples produce null statistics. The runner gives each process 120 seconds and discards its answer and diagnostic streams. It tags the source checkout's Git revision with `+dirty` when applicable. Set `MOVIO_REVISION` explicitly when benchmarking a binary built from a different checkout.

For a single turn, stdout retains the answer JSON with evidence and the legacy tool trace. Stderr carries diagnostics. Set `--trace-jsonl` to append one metadata record to a separate file. Use a separate path per concurrent CLI process.

```sh
MOVIO_REVISION="$(git rev-parse HEAD)" "$CLI" \
  --demo --demo-route local-vision --mood off \
  --image Evaluation/Benchmark/frame.png --knowledge Evaluation/play-fixture.json \
  --prompt "Who wrote this play and what color is the square?" \
  --trace-jsonl turn.jsonl
```

The CLI answer's `turnID` joins to the trace's `turn_id`. Ctrl-C cancels an active CLI turn and flushes its trace when it can unwind. A force-killed process can leave no turn row. [Example offline trace](../Evaluation/Benchmark/example-trace.jsonl).

## Schema and timing boundaries

Version 1 uses a monotonic `ContinuousClock`. All timing fields use milliseconds. An omitted timing or usage field is unobserved or inapplicable. Events sort by start time, with recorder order breaking ties. Voice event offsets start at listening start. Typed offsets start just before submit is accepted. A previously selected photo can have a negative offset because import predates submit. Durations overlap where one operation contains another. The end-to-end clock is measured directly.

| Field or event | Start and end |
| --- | --- |
| `end_to_end_ms`, `text_to_text_ms` | Typed submit or accepted finalized transcript → final answer ready in the Swift harness. CLI uses accepted prompt arguments. These fields share the input boundary and include in-turn preparation and retries. They exclude TTS and pre-submit photo selection. An exhausted turn may have a measured fallback answer. |
| `stt_listening_ms` | Successful microphone engine start → manual stop, inactivity timer firing, or recognizer final. Applies to captures that yield an accepted voice turn. |
| `stt_first_partial_ms` | Listening start → callback receipt for the first nonempty non-final transcript. |
| `stt_utterance_end_to_final_ms` | Manual stop or inactivity timer firing → accepted final transcript. These paths accept the best partial already available. The `stt` event names the source as `manual_stop`, `silence_detection`, or `recognizer_final`. The timer is based on partial-result inactivity. The stop timestamps approximate utterance end and include no estimate of true acoustic end. An unsolicited recognizer final has no independent utterance-end timestamp. |
| `utterance_end_to_answer_ms`, `utterance_end_to_first_playback_ms` | Observed manual or inactivity stop → answer ready or first observed playback. |
| `model` event | Swift starts a bounded orchestrator attempt → it classifies the reply or handles failure. Corrective attempts after failed or rejected model replies carry `retry: true`. Normal post-tool continuations have `retry: false`. |
| `provider` event | Dispatch to URLSession → response received and decoded, or transport/error handling returns. A non-streaming request has full latency and no first-token timing. Call counts include dispatched requests that fail. Token usage is included when decoded. Super VL records prepared JPEG bytes when URLSession metrics confirm a full request body was sent. The base64 and JSON overhead are outside that image byte count. |
| `tool` event | Swift receives control for a proposal → validation, cache read, or handler completion. Automatic mood starts before invoking its handler. Invalid proposal batches have rejection markers. Each repeated proposal is represented in order. |
| `image` event | Photo picker transfer, HTTPS image fetch and validation, or image resize and JPEG encoding, from stage start to return. CLI reports combined local file import and preparation. |
| `model_preparation` event | Local model preparation call → ready, failure, or interruption of this turn's wait. CLI can report GoEmotions setup for a configured directory or explicit preparation. The app records Kokoro readiness waits when needed and reports GoEmotions as `model_not_ready` when its startup preparation has yet to make the classifier available. App startup preparation outside a turn is outside the end-to-end clock. NVIDIA model readiness is opaque. |
| `tts_answer_to_first_playback_ms` | Final text ready → first Apple `didStart` delegate callback or first observed Kokoro player sample progress. The Kokoro node is checked at roughly 5 ms intervals. These are software observations of playback. Neither provides an acoustic timestamp. |
| `tts_synthesis` event | Kokoro sentence synthesis call after readiness → samples returned, error, or turn interruption. Apple speech does not expose a distinct synthesis interval here. |
| `tts_queue` event | Kokoro buffer scheduling or Apple utterance enqueue → first playback observation or queue interruption. If a buffer completes before a start is observed, queue duration is omitted. |
| `tts_playback` event | Playback start observation → completion callback handled or playback interrupted. The event names the backend. A completion with unobserved start has no duration. |
| `tts_delivery` event | Speech accepted by the speech manager → all playback completes, audio fails, or the operation is interrupted. `audio_status` records this independently of text completion. |

Filter on `executed_evidence_tools` for the unique sorted route, `evidence_tool_counts` for repeat executions, and `provider_call_counts` for zero or more remote calls. An executed handler can fail before any provider request is made. Tool dispositions are `executed`, `rejected`, and `cached`. A blocked repeated proposal is rejected. Only the automatic mood handler contributes to `mood_classification_count`. Neutral fallback or missing readiness can occur during that handler without a successful inference. Cached mood reads do not affect evidence routes.

The recorder captures input modality, mood mode, revision or bundle build, configured model identifiers, text and audio completion, bounded failure/timeout/cancellation outcomes, and fallback reasons. Default experiment records contain metadata only. Prompt text, answers, transcript and speech content, tool arguments, evidence excerpts, private reasoning, screenshot pixels and credentials are excluded from JSONL. The CLI answer JSON intentionally contains answer and evidence content. Redirect it separately if you need that output.

## Measure microphone and playback on Vision Pro

1. Build the actual visionOS app in Xcode and run on Apple Vision Pro. Set `MOVIO_TRACE_JSONL=1` in the Run scheme. Set `MOVIO_REVISION` to the build's Git revision, and configure NVIDIA and optional Tavily credentials as described in the README.
2. Run the same synthetic typed cases. For voice, attach a fresh image, then dictate each prompt using both a manual stop and a silence stop. Try the first reply while Kokoro is still preparing, then repeat when it is ready. Test an unsupported-language reply to exercise Apple fallback.
3. Interrupt while synthesis is pending and while playback is active. Start a new turn immediately after each. Check the evidence/activity panel and confirm each audio event stays with its original turn ID.
4. Download the app container from Xcode’s Devices and Simulators window. Retrieve `Documents/movio-turns.jsonl` inside the container. Each accepted turn is exported after text failure or after speech completes or stops. The panel shows the latest text trace as soon as the answer is ready and updates when delivery ends. Recording to disk is opt-in. Repeat-last-answer and the standalone voice test are outside measured turns.

The CLI workflow and a visionOS Simulator build verify the software entry points. Physical microphone capture, speech model availability, manual and silence finalization, Kokoro/Apple render timing, and system audio interruptions still need a device run. Measure with external audio capture if speaker audibility or true acoustic end-of-utterance is the experimental endpoint. Live provider timings and upload confirmation need a credentialed run.

## Run regression checks

```sh
swift test --package-path Packages/MovioAgent
python3 Scripts/check_cli.py "$CLI"
python3 -m unittest discover -s Scripts -p test_benchmark.py
```
