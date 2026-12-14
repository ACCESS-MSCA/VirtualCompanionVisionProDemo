import Foundation
import AVFoundation
import AVFAudio
internal import Combine

final class UnitySpeechManager: ObservableObject {
    let synth = AVSpeechSynthesizer()
    func configureAudioSession() {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, options: [.duckOthers])
            try session.setActive(true)
        } catch {
            print("AudioSession error:", error.localizedDescription)
        }
    }
}

// MARK: - Mood steering (manual selection)
enum UnityMood: String, CaseIterable, Identifiable {
    case happy, calm, sad, crying, angry, anxious
    var id: String { rawValue }
}

private func unityStyleBlock(for mood: UnityMood) -> String {
    switch mood {
    case .happy:
        return """
        <style>
        ToneDirective: user feels happy — keep it upbeat; add one brief celebratory line after the main answer. Use a friendly, conversational voice with natural contractions. Start with a light opener if it fits (Yeah—, Oh totally—). Keep it brief (2–4 sentences). Do not echo this block.
        </style>
        """.trimmingCharacters(in: .whitespacesAndNewlines)
    case .calm:
        return """
        <style>
        ToneDirective: user feels calm — be friendly and relaxed; plain language; no corporate tone. Use natural contractions. Keep it brief (2–4 sentences). Do not echo this block.
        </style>
        """.trimmingCharacters(in: .whitespacesAndNewlines)
    case .sad:
        return """
        <style>
        ToneDirective: user feels sad — be warm and human; add one brief encouraging line after the main answer. Use a gentle, conversational voice with natural contractions. Keep it brief (2–4 sentences). Do not echo this block.
        </style>
        """.trimmingCharacters(in: .whitespacesAndNewlines)
    case .crying:
        return """
        <style>
        ToneDirective: user is very upset — be gentle and kind; add one soft supportive line after the main answer. Keep wording simple and conversational with natural contractions. Keep it brief (2–4 sentences). Do not echo this block.
        </style>
        """.trimmingCharacters(in: .whitespacesAndNewlines)
    case .angry:
        return """
        <style>
        ToneDirective: user feels frustrated — de-escalate and be practical; add one next step after the main answer. Use a calm, conversational voice with natural contractions. Keep it brief (2–4 sentences). Do not echo this block.
        </style>
        """.trimmingCharacters(in: .whitespacesAndNewlines)
    case .anxious:
        return """
        <style>
        ToneDirective: user feels anxious — be reassuring and clear; add one simple next step after the main answer. Use a friendly, conversational voice with natural contractions. Keep it brief (2–4 sentences). Do not echo this block.
        </style>
        """.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

private func ttsParams(for mood: UnityMood) -> (rate: Float, pitch: Float) {
    switch mood {
    case .happy:   return (AVSpeechUtteranceDefaultSpeechRate * 0.95, 1.10)
    case .calm:    return (AVSpeechUtteranceDefaultSpeechRate * 0.85, 1.05)
    case .sad:     return (AVSpeechUtteranceDefaultSpeechRate * 0.80, 0.98)
    case .crying:  return (AVSpeechUtteranceDefaultSpeechRate * 0.78, 0.95)
    case .angry:   return (AVSpeechUtteranceDefaultSpeechRate * 0.90, 1.00)
    case .anxious: return (AVSpeechUtteranceDefaultSpeechRate * 0.82, 1.02)
    }
}

// MARK: - Helpers used by the Unity bridge (top-level, file scope)
fileprivate func mcSplitIntoSentences(_ text: String) -> [String] {
    var out: [String] = []
    var current = ""
    for ch in text {
        current.append(ch)
        if ".!?".contains(ch) {
            let trimmed = current.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { out.append(trimmed) }
            current = ""
        }
    }
    let tail = current.trimmingCharacters(in: .whitespacesAndNewlines)
    if !tail.isEmpty { out.append(tail) }
    return out
}

// MARK: - Unity Bridge (C-callable wrappers using @_cdecl)
// C# delegate type: void SwiftCallback(const char* message)
typealias UnityCallback = @convention(c) (UnsafePointer<CChar>?) -> Void



final class MovioUnityBridge: NSObject {
    static let shared = MovioUnityBridge()

    // Basic components reused from this file
    let speech = UnitySpeechManager()
    let stt    = SpeechToTextManager()
    let nvidia = NvidiaChatClient()

    // Config
    var nvidiaKey: String = ""
    var tavilyKey: String = ""   // reserved; not used in this minimal bridge
    var visionModel: String = NvidiaChatClient.visionModel

    // Mood used to decorate prompts and TTS parameters
    var mood: UnityMood = .calm

    // Optional callback back into Unity
    private var unityCallback: UnityCallback?

    override init() {
        super.init()
        // STT -> Unity forwarding (dispatch to main to be safe with Unity APIs)
        stt.onPartial = { [weak self] text in self?.sendToUnity("stt_partial:" + text) }
        stt.onFinal   = { [weak self] text, _ in self?.sendToUnity("stt_final:" + text) }
        stt.onError   = { [weak self] msg  in self?.sendToUnity("error:" + msg) }
        // Ensure playback session is ready for TTS
        speech.configureAudioSession()
    }

    // MARK: - Unity callback wiring
    func registerCallback(_ cb: UnityCallback?) { self.unityCallback = cb }
    private func sendToUnity(_ message: String) {
        guard let cb = unityCallback else { return }
        // Ensure callbacks land on the main thread for Unity safety
        DispatchQueue.main.async {
            message.withCString { cStr in cb(cStr) }
        }
    }

    // MARK: - Public operations
    func setConfig(nvidiaKey: String, tavilyKey: String, visionModel: String?) {
        self.nvidiaKey = nvidiaKey
        self.tavilyKey = tavilyKey
        if let m = visionModel, !m.isEmpty { self.visionModel = m }
    }

    func setMood(_ m: UnityMood) { self.mood = m }

    // STT control
    func startSTT() {
        // Stop TTS to avoid echo
        speech.synth.stopSpeaking(at: .immediate)
        stt.ensureAuthorization { [weak self] ok in
            guard let self else { return }
            guard ok else { self.sendToUnity("error:Microphone/Speech permission is required."); return }
            do {
                try self.stt.startListening(autoStopAfterSilence: 1.6)
            } catch {
                self.sendToUnity("error:Could not start microphone: \(error.localizedDescription)")
            }
        }
    }
    func stopSTT(finalize: Bool) {
        stt.stopListening(finalize: finalize)
        // Return to playback session for TTS
        speech.configureAudioSession()
    }

    // TTS
    func speak(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let voice = AVSpeechSynthesisVoice(language: "en-GB")
                 ?? AVSpeechSynthesisVoice(language: AVSpeechSynthesisVoice.currentLanguageCode())
        let (rate, pitch) = ttsParams(for: mood)
        speech.synth.stopSpeaking(at: .immediate)
        for (i, sentence) in mcSplitIntoSentences(trimmed).enumerated() {
            let u = AVSpeechUtterance(string: sentence)
            u.voice = voice
            u.rate  = rate
            u.pitchMultiplier = pitch
            u.postUtteranceDelay = (i == 0) ? 0.0 : 0.12
            speech.synth.speak(u)
        }
    }
    func stopSpeak() { speech.synth.stopSpeaking(at: .immediate) }

    // GPT-OSS text (minimal, no tool/search step here)
    func askText(_ prompt: String) {
        Task {
            do {
                let user = unityStyleBlock(for: mood) + "\n\n" + prompt
                var msgs: [ChatMessage] = [
                    .init(role: "system", content:
                          """
                          You are Movio, a friendly movie-buff friend. Speak casually with natural contractions and short openers when it feels right (Yeah—, Oh totally—). Keep it brief (2–4 sentences), direct, and warm. Use PLAIN TEXT only (no Markdown). If a <style> ToneDirective block is present in the user message, follow it in the final prose.
                          """
                    )
                ]
                // Few-shot style seeds
                msgs.append(.init(role: "user", content: "Best stage-to-film version of Macbeth?"))
                msgs.append(.init(role: "assistant", content: "I’d go with the 2015 one with Michael Fassbender—moody, brutal, and gorgeous. If you want something bolder, the Coen version with Denzel Washington is stark and theatrical. Your call: classic grit or minimalist chill."))
                msgs.append(.init(role: "user", content: "Feel-good musical tonight?"))
                msgs.append(.init(role: "assistant", content: "Go La La Land if you want dreamy jazz and bittersweet smiles. If you want pure sparkle, The Greatest Showman is popcorn joy. Tell me your vibe and I’ll dial it in."))
                // Actual turn
                msgs.append(.init(role: "user", content: user))

                let res = try await nvidia.send(messages: msgs,
                                                apiKey: nvidiaKey,
                                                model: NvidiaChatClient.lightningModel,
                                                maxTokens: 480,
                                                temperature: 0.65,
                                                topP: 0.95,
                                                responseFormat: nil)
                var answer = (res.choices.first?.message?.content ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if !answer.isEmpty, shouldFriendlyRewrite(answer) {
                    if let rewritten = try? await friendlyRewrite(answer, mood: self.mood), !rewritten.isEmpty {
                        answer = rewritten
                    }
                }
                if answer.isEmpty { self.sendToUnity("answer:gpt-oss:\nSorry — I couldn’t generate an answer.") }
                else { self.sendToUnity("answer:gpt-oss:\n" + answer) }
            } catch {
                self.sendToUnity("error:" + error.localizedDescription)
            }
        }
    }

    // Heuristic: when should we rewrite to a friendlier tone?
    private func shouldFriendlyRewrite(_ text: String) -> Bool {
        let t = text.lowercased()
        if t.contains("sources:") { return true }
        if t.contains("according to") { return true }
        if t.contains("is scheduled") { return true }
        if t.contains("in conclusion") || t.contains("in summary") { return true }
        if t.contains("the film is") || t.contains("the movie is") { return true }
        if t.count > 420 { return true } // too long for a snappy buddy tone
        return false
    }

    // One-shot style pass with GPT‑OSS (fast, ~100–150 tokens)
    private func friendlyRewrite(_ text: String, mood: UnityMood) async throws -> String {
        let sys = """
        Rewrite the user's answer so it sounds like a friendly movie‑buff friend. Keep all facts. Plain text only (no markdown). Use natural contractions and a light opener if it fits (Yeah—, Oh totally—). Limit to 2–4 short sentences. Drop any formal phrasing (no "According to", no report tone). Do not include a Sources section unless explicitly asked. If a <style> ToneDirective block appears, follow it.
        """
        let msgs: [ChatMessage] = [
            .init(role: "system", content: sys),
            .init(role: "user", content: unityStyleBlock(for: mood) + "\n\n" + text)
        ]
        let res = try await nvidia.send(messages: msgs,
                                        apiKey: nvidiaKey,
                                        model: NvidiaChatClient.lightningModel,
                                        maxTokens: 220,
                                        temperature: 0.7,
                                        topP: 0.95,
                                        responseFormat: nil)
        return (res.choices.first?.message?.content ?? text).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // Image question via NVIDIA (expects base64 JPEG/PNG string from Unity)
    func askVision(base64Image: String, prompt: String) {
        Task {
            do {
                guard let data = Data(base64Encoded: base64Image) else {
                    self.sendToUnity("error:Invalid base64 image data"); return
                }
                let dataURL = "data:image/jpeg;base64," + data.base64EncodedString() // assume JPEG; works for PNG too
                let system = "Write the final answer as Movio. Start conversational and human — natural contractions and a short opener if it fits. Keep it brief (2–4 sentences), plain text only (no markdown). Then add exactly one line: Fun fact: …"
                let msgs: [VisionMessage] = [
                    VisionMessage(role: "system", content: [VisionContentPart(type: "text", text: system, image_url: nil)]),
                    VisionMessage(role: "user", content: [
                        VisionContentPart(type: "text", text: unityStyleBlock(for: mood), image_url: nil),
                        VisionContentPart(type: "text", text: prompt, image_url: nil),
                        VisionContentPart(type: "image_url", text: nil, image_url: VisionImageURL(url: dataURL))
                    ])
                ]
                let text = try await nvidia.visionChat(messages: msgs,
                                                       apiKey: nvidiaKey,
                                                       model: visionModel,
                                                       maxTokens: 512,
                                                       temperature: 0.5)
                let answer = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if answer.isEmpty { self.sendToUnity("answer:qwen-vl:\nSorry — I couldn’t generate an answer.") }
                else { self.sendToUnity("answer:qwen-vl:\n" + answer) }
            } catch {
                self.sendToUnity("error:" + error.localizedDescription)
            }
        }
    }
}

// MARK: - C-callable exports for Unity (IL2CPP)



@_cdecl("movioSetConfig")
public func movioSetConfig(_ nvidiaKey: UnsafePointer<CChar>?,
                           _ tavilyKey: UnsafePointer<CChar>?,
                           _ unusedToken: UnsafePointer<CChar>?,
                           _ visionModel: UnsafePointer<CChar>?) {
    let n = nvidiaKey.flatMap { String(cString: $0) } ?? ""
    let t = tavilyKey.flatMap { String(cString: $0) } ?? ""
    let m = visionModel.flatMap { String(cString: $0) }
    // Keep the unused third argument for compatibility with existing Unity builds.
    MovioUnityBridge.shared.setConfig(nvidiaKey: n, tavilyKey: t, visionModel: m)
}

@_cdecl("movioSetMood")
public func movioSetMood(_ moodName: UnsafePointer<CChar>?) {
    let name = (moodName.flatMap { String(cString: $0) } ?? "calm").lowercased()
    let map: [String: UnityMood] = ["happy": .happy, "calm": .calm, "sad": .sad, "crying": .crying, "angry": .angry, "anxious": .anxious]
    MovioUnityBridge.shared.setMood(map[name] ?? .calm)
}

@_cdecl("movioStartSTT")
public func movioStartSTT() { MovioUnityBridge.shared.startSTT() }

@_cdecl("movioStopSTT")
public func movioStopSTT(_ finalize: Int32) { MovioUnityBridge.shared.stopSTT(finalize: finalize != 0) }

@_cdecl("movioSpeak")
public func movioSpeak(_ text: UnsafePointer<CChar>?) {
    let s = text.flatMap { String(cString: $0) } ?? ""
    MovioUnityBridge.shared.speak(s)
}

@_cdecl("movioStopSpeak")
public func movioStopSpeak() { MovioUnityBridge.shared.stopSpeak() }

@_cdecl("movioAskText")
public func movioAskText(_ prompt: UnsafePointer<CChar>?) {
    let p = prompt.flatMap { String(cString: $0) } ?? ""
    MovioUnityBridge.shared.askText(p)
}

@_cdecl("movioAskVisionBase64")
public func movioAskVisionBase64(_ base64Image: UnsafePointer<CChar>?, _ prompt: UnsafePointer<CChar>?) {
    let b64 = base64Image.flatMap { String(cString: $0) } ?? ""
    let p   = prompt.flatMap      { String(cString: $0) } ?? ""
    MovioUnityBridge.shared.askVision(base64Image: b64, prompt: p)
}

