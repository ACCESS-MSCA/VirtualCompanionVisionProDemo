# Movio — Virtual Companion for visionOS

Movio is an experimental research companion for people watching films, theatre and other performing arts. It combines conversation, optional web search, screenshot questions, speech input/output and manual mood control in a standalone SwiftUI application.

This is **Movio V0.1 with NVIDIA Nemotron 3.5 Lightning**, replacing the deprecated NVIDIA GPT-OSS text endpoint. The standalone app runs without Unity.

## Status

The Lightning text adapter has passed authenticated chat, JSON planning and search-result continuation checks. The updated standalone application builds for visionOS Simulator and the visionOS device SDK and launches in the simulator. Full GUI chat/audio, real Tavily/Qwen service calls and physical Vision Pro behavior have not been validated end to end for this update.

V0.1 uses Apple speech synthesis and manual moods. Kokoro and automatic emotion inference belong to V0.2; local play knowledge and the bounded native tool harness belong to V0.3. They are not included in this source snapshot.

## Features

| Feature | V0.1 implementation |
| --- | --- |
| Text conversation | `nvidia/nemotron-3.5-lightning-30b-a3b` through NVIDIA Integrate |
| Optional web search | JSON action planning, Tavily search and final-answer composition |
| Screenshot questions | Qwen-VL through Hugging Face Router, or an optional ModelScope route |
| Speech input | Apple's Speech framework and `AVAudioEngine`, with push-to-talk and silence detection |
| Speech output | Apple `AVSpeechSynthesizer`, repeat-last-answer and stop controls |
| Mood steering | Manual `happy`, `calm`, `sad`, `crying`, `angry` and `anxious` delivery through style instructions, rate and pitch presets |
| Conversation interface | Chat history, engine badge, screenshot picker, image URL input and clear-conversation control |

Mood selection controls delivery; it is not an emotion diagnosis. No automatic mood classifier is present in V0.1.

## Setup

Use a Mac with Xcode and the visionOS SDK. The existing standalone project was checked with Xcode 26.6 and targets visionOS 26.1 or later. A physical headset requires a signing team and compatible visionOS version.

### Using this two-file source snapshot

This upload contains:

```text
README.md           setup, behavior, configuration, licenses and acknowledgment
ContentView.swift   SwiftUI view, model clients, search, speech, moods and legacy bridge
```

`ContentView.swift` includes the updated NVIDIA client and all of its request/response types. It does not require a separate `NvidiaChatClient.swift`. If your project already contains that separate client from the development copy, remove it from the app target before using this combined file to avoid duplicate type definitions.

These two files are a source snapshot, not a complete Xcode project. Replace `ContentView.swift` in your existing visionOS app, retaining its app entry point, project settings and resources. To use a fresh visionOS project, its window scene must present `ContentView()`; keep only one `@main` app type.

The app needs the following nonempty Info.plist permission descriptions:

| Key | Example description |
| --- | --- |
| `NSMicrophoneUsageDescription` | Movio needs access to the microphone to listen to your questions. |
| `NSSpeechRecognitionUsageDescription` | Movio uses speech recognition to convert your voice into text so you can talk to the assistant. |

Check generated Xcode Info.plist build settings too: an empty generated override can replace a valid description in a source plist. This override was corrected in the development project; replacing this Swift file alone does not change another project's build settings.

### API keys

For NVIDIA, expand **NVIDIA API key · this session** above the conversation and paste your personal key into the secure field. The app holds that entry only in memory until it closes. The supplied source contains no embedded API keys.

Alternatively, configure the following environment variables in your local Xcode Run scheme:

| Variable | Purpose |
| --- | --- |
| `NVIDIA_API_KEY` | Nemotron Lightning conversation; takes precedence over the alias below |
| `MOVIO_NVIDIA_API_KEY` | Alternative NVIDIA key variable |
| `MOVIO_TAVILY_API_KEY` | Optional Tavily search |
| `MOVIO_HF_TOKEN` | Optional Qwen-VL inference through Hugging Face Router |
| `MOVIO_MODELSCOPE_TOKEN` | Optional ModelScope vision route |

Only NVIDIA has a key-entry field in this V0.1 interface. The upload copy reads optional search/vision keys from the environment. `.env` files are not loaded automatically. Keep credentials out of Swift literals, README examples and shared scheme files.

The default vision model is `Qwen/Qwen2.5-VL-72B-Instruct:nebius`. Changing `hfModel` to a supported model ending in `:modelscope` selects the existing ModelScope adapter. Provider availability, token permissions and billing must be checked separately. These vision/search routes were preserved rather than newly validated.

## Usage

1. Build and run the standalone app in an Apple Vision Pro simulator or on a paired headset.
2. Supply your NVIDIA key and type a question, such as “Who directed Arrival (2016)?”
3. Select a mood to explore differences in wording and speech delivery. Use **Repeat last answer** to replay the latest response or **Stop** to stop speech.
4. Ask a current-information question to exercise web planning once Tavily is configured. A failed lookup does not verify a fact.
5. Attach a screenshot using **Screenshot**, or enter an HTTPS image URL, to use the existing vision route. With no typed question, the app supplies a default image-description request.
6. Use **Speak** for microphone input after granting permissions. Simulator microphone/recognition support is limited and does not demonstrate headset behavior.

An attached image routes the V0.1 turn through Qwen's vision flow. Optional, orchestrator-selected frame inspection is a V0.3 feature, not V0.1 behavior. A screenshot is a still image and cannot establish unseen earlier events or motion.

## Architecture

```text
Typed question / final microphone transcript
    → conversation context and selected manual mood
    → Nemotron Lightning JSON planning
        → final action: compose the conversational answer
        → search_web action: Tavily result → compose the final answer
    → existing tone handling
    → display the final answer → Apple speech

Screenshot or image URL + question
    → image preparation → existing Qwen vision planning
    → optional web search → final answer and tone handling
    → display the final answer → Apple speech
```

| Component in ContentView.swift | Responsibility |
| --- | --- |
| `NvidiaChatClient` | NVIDIA request construction, message normalization, token limits, status checks and final-content decoding |
| `HFVLMClient` and ModelScope adapter | Existing remote Qwen image/text requests |
| `ContentView` | Conversation UI, JSON action planning, Tavily search and answer composition |
| `SpeechManager` | Apple speech synthesis, voices, playback session and manual mood delivery |
| `SpeechToTextManager` | Microphone capture, recognition permissions, partial/final transcripts and silence handling |
| `MoodTag`, `styleBlock(for:)`, speech presets | Manual wording and speech-delivery preferences |
| `MovioUnityBridge` and C exports | Retained legacy integration surface; unused by the standalone app |

### Lightning request settings

The NVIDIA endpoint remains `https://integrate.api.nvidia.com/v1/chat/completions`. The model is now `nvidia/nemotron-3.5-lightning-30b-a3b`.

The Swift adaptation uses temperature `1`, top-p `0.95`, thinking enabled, a default total output limit of 4,096 tokens and a reasoning budget of at most 1,024 tokens, capped at half the requested total. Requests time out after 60 seconds. It uses `stream: false` because this V0.1 interface displays and speaks completed answers.

Only final `message.content` is decoded. Separate `reasoning_content` is not retained, displayed, logged or spoken. Empty, incomplete, oversized or reasoning-marked final responses are rejected. The client prepares a leading system message followed by alternating user/assistant turns, and treats search evidence as untrusted conversation content rather than system instructions.

V0.1 retains JSON action planning and its existing retry/tone flow. It does not implement V0.3's bounded native function-calling loop. The Lightning API accepted JSON output requests in authenticated checks; a native tool-call round trip has not been established by this update.

### Local and remote processing

- **Remote:** NVIDIA conversation and tone requests; Tavily searches; Qwen image inference through Hugging Face or ModelScope. A supplied image URL also contacts that image host.
- **System frameworks:** SwiftUI, microphone/audio handling, Apple speech synthesis and Speech recognition. The existing request setting for on-device recognition does not establish availability for every device or language.

No Nemotron or Qwen model weights are bundled. This version does not provide an offline conversation model. Multiple remote requests may occur for a single user question.

### Legacy Unity bridge

The file retains C exports such as `movioSetConfig`, `movioSetMood`, `movioAskText`, `movioAskVisionBase64`, `movioStartSTT`, `movioStopSTT`, `movioSpeak` and `movioStopSpeak`.

The legacy bridge was not migrated or validated in this standalone update. Its explicit GPT-OSS model selections and legacy event labels remain historical integration code. Do not treat this snapshot as a verified Lightning migration for Unity. Running the SwiftUI app does not initialize a Unity runtime.

## Validation and limitations

Validation recorded on 29 November 2026:

| Check | Result |
| --- | --- |
| Authenticated Lightning provider probes | HTTP 200 for a plain factual answer, JSON final-action planning and JSON search planning |
| Actual Swift client integration | Selected `search_web`, then returned a plain-text limitation after a clearly labelled fixture search result |
| Focused Swift adapter checks | Passed request settings, missing-key rejection, message preparation, evidence isolation, reasoning exclusion and incomplete-response rejection |
| Development project SDK builds | visionOS Simulator and unsigned visionOS device SDK builds passed |
| Combined single-file upload | Built successfully for visionOS Simulator without a separate NVIDIA client file; credential-pattern scan passed |
| Simulator launch | Updated standalone application launched; NVIDIA key control visually inspected |
| Real Tavily search and Qwen vision | Not validated for this update; continuation checks used fixture search evidence |
| Full GUI chat, secure-field paste and audible playback | Not established by the automated simulator checks |
| Physical Vision Pro behavior | Not tested |

The original adapter's successful tests do not prove that every model answer, search choice or mood rewrite is correct. The model may produce inaccurate answers or unsupported claims. V0.1 retains prototype limitations in cancellation, turn isolation and evidence handling that V0.3 addresses separately. Provider quotas, pricing and endpoint availability may change; check [NVIDIA's model page](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b) before relying on its advertised prototype endpoint.

## License

A project-wide license for Movio's own application code has not yet been specified in the supplied standalone project. Existing authorship notices are retained. This README does not apply the licenses of external models to Movio's own code.

External models, services and SDKs keep their respective licenses and terms:

| Component | Source / use | License or terms |
| --- | --- | --- |
| NVIDIA Nemotron 3.5 Lightning 30B A3B | [NVIDIA model card](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard); remote text inference | OpenMDW License Agreement 1.1 for the model; separate NVIDIA API Trial Terms for the hosted trial service |
| Qwen2.5-VL-72B-Instruct | [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct); existing remote vision route | Checkpoint-specific [Qwen license](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct/blob/main/LICENSE); hosting-provider terms also apply |
| Hugging Face Router / optional ModelScope | Existing vision hosting adapters | Respective service terms, permissions, charges and quotas |
| Tavily | [Tavily](https://www.tavily.com/); optional external search | Tavily service terms; retrieved content retains its original rights and attribution |
| Apple frameworks and RealityKit template resources | SwiftUI, Speech, AVFoundation, PhotosUI and RealityKit | Applicable Apple SDK/resource terms and existing source notices |

The model license and hosted-service terms are separate. Models are accessed remotely rather than redistributed as weights in this snapshot. Play text, screenshots, images and web content retain their own rights. V0.2/V0.3 model/runtime dependencies are outside this version's dependency list.

## Acknowledgement

This work is part of the [ACCESS](https://cordis.europa.eu/project/id/101129865) project, which has received funding from the European Union's Horizon Europe research and innovation programme under the Marie Skłodowska-Curie grant agreement No 101129865.

Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.
