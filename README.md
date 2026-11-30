# Movio — Virtual Companion for visionOS

Movio is a virtual companion for Apple Vision Pro that you can talk to while watching films, theatre and other performances. Ask it about what you're seeing, by voice or text, or show it an image, and it answers aloud in the mood you choose. Movio is a research prototype from the [ACCESS](https://cordis.europa.eu/project/id/101129865) project.

## Quick start

**Requirements:** a Mac with Xcode 26.6 or later (the app targets visionOS 26.1 and later) and an [NVIDIA API key](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b).

1. Clone the repository and open the project:
   ```sh
   git clone https://github.com/ACCESS-MSCA/VirtualCompanionVisionProDemo.git
   open VirtualCompanionVisionProDemo/VirtualCompanionVisionProDemo.xcodeproj
   ```
2. In Xcode, choose **Apple Vision Pro** as the run destination and press **⌘R**. To run on a headset, first select your team under **Signing & Capabilities**.
3. In the app, expand **NVIDIA API key · this session** and paste your key.
4. Ask a question, such as “Who directed Arrival (2016)?”

Web search also needs a Tavily key; see [Configuration](#configuration).

## Features

| Feature | What it does | Powered by |
| --- | --- | --- |
| Conversation | Answers questions about films, theatre and performances, keeping the chat history | NVIDIA Nemotron 3.5 Lightning |
| Web search | Looks up current information when a question needs it (optional) | Tavily |
| Image questions | Answers questions about an image from your Photos library or an HTTPS URL | NVIDIA Nemotron 3.5 Super VL |
| Voice input | Tap **Speak** to ask aloud; listening stops after a short pause | Apple Speech |
| Spoken answers | Reads each answer aloud, with **Repeat last answer** and **Stop** controls | Apple speech synthesis |
| Moods | Choose happy, calm, sad, crying, angry or anxious to change the wording, speaking rate and pitch | Prompt styles and voice presets |

Moods are chosen by you; Movio does not detect emotions. A label at the top shows which model is answering.

## Configuration

### API keys

Only the NVIDIA key is required. You can paste it into the app, which keeps it in memory until the app closes, or set it as an environment variable. The Tavily key can only be set as an environment variable.

| Variable | Used for | Get a key |
| --- | --- | --- |
| `NVIDIA_API_KEY` (or `MOVIO_NVIDIA_API_KEY`) | Conversation and image questions | [NVIDIA](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b) |
| `MOVIO_TAVILY_API_KEY` | Web search | [Tavily](https://www.tavily.com/) |

To set them, open **Product › Scheme › Edit Scheme… › Run › Arguments** and add them under **Environment Variables**. Leave **Shared** unticked so the scheme, and your keys, stay out of git. `.env` files are not loaded.

### Vision model

Image questions use `nvidia/nemotron-3.5-super-vl-120b-a12b`, on the same NVIDIA endpoint and key as the conversation. To use another NVIDIA vision model, change `visionModel` in `ContentView.swift`. A model name ending in `:modelscope` switches to ModelScope, which needs a `MOVIO_MODELSCOPE_TOKEN` environment variable ([get a token](https://modelscope.cn/), [user agreement](https://www.modelscope.cn/protocol/%E7%94%A8%E6%88%B7%E5%8D%8F%E8%AE%AE)).

### Permissions

The app asks for microphone and speech-recognition access the first time you tap **Speak**. The permission messages are already set in `Info.plist`.

## Usage

**Ask a question.** Type in **Type your prompt…** and tap **Send**, or tap **Speak** and talk; your words appear as you speak and are sent automatically when you pause. Answers appear in the chat and are read aloud. Use **Repeat last answer** to hear one again, **Stop** to silence it, and **Clear Conversation** to start over.

**Change the mood.** Pick one from the **Mood** menu; it applies to the next answer.

**Ask about an image.** Tap **Screenshot** to choose an image from Photos, or paste an HTTPS link into **Image URL (optional)**, then ask your question. If you leave the question empty, Movio describes the image. The image is cleared after each answer. Movio sees only that one still frame, not what happened before or after it.

**Get current information.** With a Tavily key set, Movio searches the web on its own when a question needs it. If the search fails, the answer has not been checked against the web.

> In the simulator, microphone and speech recognition are limited; use a headset to test voice input properly.

## Architecture

```text
Question (typed, or spoken and transcribed on device)
    → Nemotron: plan an action, using the chat history
        → answer directly
        → or search_web: Tavily → Nemotron composes the answer
    → Nemotron: tone rewrite (friendly rewrite if stiff, then the chosen mood)
    → show the answer → speak it with Apple speech, at the mood's rate and pitch

Image (Photos or HTTPS link) + question
    → resize and compress the image
    → Nemotron Super VL: plan an action from the image and question (JSON)
        → ask_user: show and speak the follow-up question (stops here)
        → final, or search_web: Tavily
    → Nemotron Super VL: write the answer as plain text, using any search result
    → Nemotron: tone rewrite → show → speak
```

Each question makes several remote model calls, usually 2–4.

### Files

```text
VirtualCompanionVisionProDemo.xcodeproj    Xcode project
VirtualCompanionVisionProDemo/
  VirtualCompanionVisionProDemoApp.swift   app entry point: main window and immersive space
  ContentView.swift                        almost all app logic (see below)
  AppModel.swift                           immersive-space state
  ImmersiveView.swift                      RealityKit immersive scene (template, unused)
  ToggleImmersiveSpaceButton.swift         open/close button for the space (template, unused)
  Info.plist, Assets.xcassets              permissions and assets
Packages/RealityKitContent/                RealityKit content package
VirtualCompanionVisionProDemoTests/        offline and optional live tests
docs/                                      README images
```

### Main types in `ContentView.swift`

| Type | Responsibility |
| --- | --- |
| `ContentView` | Interface, action planning, image preparation, tone rewrites and the optional ModelScope route (`modelScopeChat`, off by default) |
| `NvidiaChatClient` | Nemotron text requests (`send`) and image requests (`visionChat`): request building, token limits, error handling and final-answer decoding |
| `TavilyClient` | Tavily search requests, errors and result formatting |
| `SpeechManager` | Speaking answers with Apple speech synthesis |
| `SpeechToTextManager` | Microphone capture, permissions, live transcripts and stopping after a pause |
| `MoodTag`, `styleBlock(for:)`, `ttsParams(for:)` | The six moods, their wording guides and their speech rate and pitch |
| `MovioUnityBridge` and C exports | Legacy Unity integration; unused by the app |

### Where your data goes

Your questions, the chat history and any images you attach are sent to the remote services below; your voice is not.

- **Sent to NVIDIA:** every question with the chat history, for planning, answers and tone rewrites, and any images you attach.
- **Sent to Tavily:** search queries, when a question needs a web search.
- **Fetched from its host:** an image link, when you paste one.
- **Kept on the device:** speech recognition (on-device only), speech synthesis and the interface.

No model runs offline, and no model weights are included in this repository.

## Developer notes

### Nemotron requests

`NvidiaChatClient` sends non-streaming requests to `https://integrate.api.nvidia.com/v1/chat/completions`:

| Setting | Text (`send`) | Images (`visionChat`) |
| --- | --- | --- |
| Model | `nvidia/nemotron-3.5-lightning-30b-a3b` | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| Temperature / top-p | `1` / `0.95` | `0.2` / model default |
| Output limit | 4,096 tokens by default, clamped to 128–32,768 | 192 for planning and 400 for the answer in the app (512 by default), clamped to 64–32,768 |
| Response format | JSON for planning, plain text for answers | JSON for planning, plain text for answers |
| Thinking | Enabled, reasoning budget at most 1,024 tokens or half the output limit (Lightning only) | Disabled, so short planning calls are not used up |
| Images | — | Sent as a base64 data URL in an `image_url` content part |
| Timeout | 60 seconds | 60 seconds |

- **Message order:** one system message, then the conversation turns, ending with the user. Text requests merge consecutive turns from the same role; image requests send text-only messages as plain strings.
- **Search results:** passed as conversation content labelled as untrusted, never as system instructions.
- **What is kept:** only the final `message.content`. `reasoning_content` is never stored, shown, logged or spoken.
- **What is rejected:** a response over 1 MB, one that did not finish normally (`finish_reason` is not `stop`), an empty one, or one containing `<|` or `<think`.

Tool use is JSON action planning (see [Architecture](#architecture)), not native function calling; native tool calls have not been tested with Lightning.

### Tests

The offline tests cover `NvidiaChatClient` (text and image request settings, message preparation, response checks and HTTP errors), `TavilyClient` (request, result formatting and errors) and the mood list. They use a stubbed network, so they need no API keys. Run them in Xcode with **⌘U** on an Apple Vision Pro simulator, or from the command line:

```sh
xcodebuild test -project VirtualCompanionVisionProDemo.xcodeproj \
  -scheme VirtualCompanionVisionProDemo \
  -destination 'platform=visionOS Simulator,name=Apple Vision Pro'
```

Five optional live tests call the real services: Nemotron answers a question; Nemotron Super VL names the colour of a generated image, plans in JSON with the app's planning prompt, and writes a plain-text answer with the app's answer prompt; and Tavily runs a search. Each runs only when its key is set and is skipped otherwise. Each run uses a little API credit. To run them, add the keys with a `TEST_RUNNER_` prefix (Xcode removes it before passing them to the tests):

```sh
TEST_RUNNER_NVIDIA_API_KEY=… TEST_RUNNER_MOVIO_TAVILY_API_KEY=… \
  xcodebuild test -project VirtualCompanionVisionProDemo.xcodeproj \
  -scheme VirtualCompanionVisionProDemo \
  -destination 'platform=visionOS Simulator,name=Apple Vision Pro'
```

Speech, the interface and the ModelScope route are not covered by tests.

### Reusing the code in another project

Copy `ContentView.swift` into the app target; it contains the NVIDIA client and all its types. The app's window must present `ContentView()`, and there must be only one `@main` type. Check the target's generated Info.plist settings too: an empty `NSMicrophoneUsageDescription` or `NSSpeechRecognitionUsageDescription` there overrides the value in `Info.plist`.

### Immersive space

The app declares a full-immersion `ImmersiveSpace` that loads the `Immersive` scene from `RealityKitContent`, but `ToggleImmersiveSpaceButton` is never shown, so the space cannot be opened. This is unused Xcode template code.

### Legacy Unity bridge

`MovioUnityBridge` exposes C functions for a Unity front end: `registerUnityCallback`, `movioSetConfig`, `movioSetMood`, `movioAskText`, `movioAskVisionBase64`, `movioStartSTT`, `movioStopSTT`, `movioSpeak` and `movioStopSpeak`. Its image calls use the same NVIDIA vision model as the app, but its text calls still request `openai/gpt-oss-20b`, which NVIDIA has deprecated, so they are expected to fail until they are moved to Nemotron Lightning. `movioSetConfig` keeps its third argument (formerly a Hugging Face token) so existing Unity builds still link, but ignores it. The SwiftUI app does not use the bridge.

## Validation and limitations

### Tested

| Check | Date | Result |
| --- | --- | --- |
| Build of this repository for visionOS Simulator (Xcode 27.0) | 30 Nov 2026 | Passed |
| Offline tests in this repository (visionOS 27.0 simulator) | 30 Nov 2026 | 34 tests, 48 cases, all passed |
| Live tests with real keys | 30 Nov 2026 | All 5 passed: Nemotron text; Nemotron Super VL image description, JSON planning and plain-text answer (with the app's prompts); Tavily search |
| Simulator and unsigned device builds of the development copy (Xcode 26.6) | 29 Nov 2026 | Passed; no credentials found in the source |
| App launch in the simulator | 29 Nov 2026 | Launched; NVIDIA key field checked by eye |

### Not tested

- Image questions in the app, end to end
- A full chat in the interface, pasting into the key field, and hearing spoken answers
- Apple Vision Pro hardware

### Known limitations

- Answers, search decisions and mood rewrites can be wrong; the model can make unsupported claims.
- Stopping a request midway, and keeping each question's search results separate from the next, are prototype quality.
- Voice input works only on devices and languages with on-device speech recognition.
- Image answers come from a different model than earlier versions (Qwen2.5-VL), so they may differ.
- Automated tests cover the NVIDIA and Tavily clients and the mood list, not speech or the interface.
- The immersive space cannot be opened, and the legacy Unity bridge still uses a deprecated model.
- NVIDIA's hosted endpoint, quotas and pricing may change.

## License

Apache License 2.0, see `LICENSE`. External models, services and SDKs keep their own licenses and terms:

| Dependency | Source | License |
| --- | --- | --- |
| NVIDIA Nemotron 3.5 Lightning 30B A3B | [NVIDIA model card](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard) | [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) |
| NVIDIA Nemotron 3.5 Super VL 120B A12B | [NGC model card](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/nemotron-3.5-super-vl-120b-a12b/-/model-card) | [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) |
| Tavily | [Tavily](https://www.tavily.com/) | [Tavily Platform Terms of Service](https://www.tavily.com/terms) |
| Apple frameworks and RealityKit template resources | Apple SDK: SwiftUI, Speech, AVFoundation, PhotosUI and RealityKit | [Xcode and Apple SDKs Agreement](https://developer.apple.com/support/terms/) |

## Acknowledgement

<img src="docs/eu-flag.svg" alt="EU emblem" height="60" align="left">

This work is part of the [ACCESS](https://cordis.europa.eu/project/id/101129865) project, which has received funding from the European Union's Horizon Europe research and innovation programme under the Marie Skłodowska-Curie grant agreement No 101129865.

Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.
