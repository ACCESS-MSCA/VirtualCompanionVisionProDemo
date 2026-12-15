import AVFoundation
internal import Combine
import NaturalLanguage
import MovioVoiceRuntime
import MovioAgent

@MainActor
final class SpeechManager: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published private(set) var isSpeaking = false
    @Published private(set) var isPreparing = false
    @Published private(set) var modelStatus = "Kokoro will download at startup"
    @Published private(set) var playbackStatus = "Kokoro (default)"
    @Published private(set) var firstAudioMs: Int?
    private let kokoro = KokoroEngine()
    private let synth = AVSpeechSynthesizer()
    private let audioEngine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let pitch = AVAudioUnitTimePitch()
    private var playbackTask: Task<Void, Never>?
    private var operationID = UUID()
    private var playbackCompletion: CheckedContinuation<Void, Error>?
    private var appleUtterance: AVSpeechUtterance?
    private var turn: TurnTrace?
    private var onFinished: (() -> Void)?
    private var speechRequested: TurnTrace.Instant?
    private var stage: (category: String, name: String, start: TurnTrace.Instant)?
    private var queued: (provider: String, start: TurnTrace.Instant)?
    private var playing: (provider: String, start: TurnTrace.Instant)?
    private var renderMonitor: Task<Void, Never>?
    private var bufferID: UUID?

    // Keep the delegate argument alive across the actor hop. Only object identity is read.
    private struct UtteranceIdentity: @unchecked Sendable {
        let utterance: AVSpeechUtterance
        var id: ObjectIdentifier { ObjectIdentifier(utterance) }
    }

    override init() {
        super.init()
        synth.delegate = self
        audioEngine.attach(player)
        audioEngine.attach(pitch)
        let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1)!
        audioEngine.connect(player, to: pitch, format: format)
        audioEngine.connect(pitch, to: audioEngine.mainMixerNode, format: format)
    }

    func configureAudioSession() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .measurement,
                                options: [.duckOthers, .allowBluetoothHFP, .allowBluetoothA2DP])
        try session.setActive(true)
    }

    func prepare() async {
        guard !isPreparing else { return }
        isPreparing = true
        modelStatus = "Downloading / loading Kokoro on this device…"
        defer { isPreparing = false }
        do {
            try await kokoro.prepare()
            modelStatus = "Kokoro ready — on-device"
        } catch {
            modelStatus = "Kokoro unavailable: \(error.localizedDescription). Retry model preparation."
        }
    }

    func speak(_ text: String, mood: TurnMood, gender: VoiceGender,
               turn: TurnTrace? = nil, onFinished: (() -> Void)? = nil) {
        stop()
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let id = operationID
        self.turn = turn
        self.onFinished = onFinished
        speechRequested = TurnTrace.clock.now
        isSpeaking = true
        firstAudioMs = nil
        playbackTask = Task { [weak self] in
            guard let self else { return }
            let tokenizer = NLTokenizer(unit: .sentence)
            tokenizer.string = trimmed
            var sentences: [String] = []
            tokenizer.enumerateTokens(in: trimmed.startIndex..<trimmed.endIndex) { range, _ in
                sentences.append(String(trimmed[range])); return true
            }
            if sentences.isEmpty { sentences = [trimmed] }
            let language = NLLanguageRecognizer()
            language.processString(trimmed)
            if let detected = language.dominantLanguage, detected != .english {
                self.speakApple(trimmed, mood: mood, gender: gender, language: detected.rawValue,
                                reason: "unsupported_language", displayReason: "Kokoro prototype supports English")
                return
            }
            for index in sentences.indices {
                guard self.operationID == id, !Task.isCancelled else { return }
                do {
                    self.playbackStatus = "Kokoro — preparing speech"
                    let ready = await self.kokoro.isReady
                    guard self.operationID == id, !Task.isCancelled else { return }
                    if !ready {
                        self.stage = ("model_preparation", "kokoro", TurnTrace.clock.now)
                        try await self.kokoro.prepare()
                        guard self.operationID == id, !Task.isCancelled else { return }
                        self.endStage("ok")
                    }
                    self.stage = ("tts_synthesis", "kokoro", TurnTrace.clock.now)
                    let samples = try await self.kokoro.synthesize(sentences[index],
                        voice: gender == .male ? "am_michael" : "af_heart", speed: mood.prosody.speed)
                    try Task.checkCancellation()
                    guard self.operationID == id else { return }
                    self.endStage("ok")
                    self.modelStatus = "Kokoro ready — on-device"
                    self.playbackStatus = "Kokoro — on-device playback"
                    try await self.play(samples, pitchCents: mood.prosody.pitchCents, id: id)
                } catch is CancellationError {
                    if self.operationID == id { self.finishDelivery("cancelled") }
                    return
                }
                catch {
                    guard self.operationID == id, !Task.isCancelled else { return }
                    let reason: String
                    switch self.stage?.category {
                    case "model_preparation": reason = "kokoro_preparation_failed"
                    case "tts_synthesis": reason = "kokoro_synthesis_failed"
                    default: reason = "kokoro_playback_failed"
                    }
                    self.endStage(TurnTrace.failure(error))
                    self.speakApple(sentences[index...].joined(separator: " "), mood: mood, gender: gender,
                                    language: "en-GB", reason: reason, displayReason: error.localizedDescription)
                    return
                }
            }
            guard self.operationID == id else { return }
            self.playbackStatus = "Kokoro — finished"
            self.finishDelivery("completed")
        }
    }

    func stop(reason: String = "stopped") {
        operationID = UUID()
        playbackTask?.cancel()
        playbackTask = nil
        renderMonitor?.cancel()
        renderMonitor = nil
        bufferID = nil
        player.stop()
        audioEngine.stop()
        let completion = playbackCompletion
        playbackCompletion = nil
        completion?.resume(throwing: CancellationError())
        appleUtterance = nil
        synth.stopSpeaking(at: .immediate)
        finishDelivery(reason)
    }

    private func endStage(_ outcome: String) {
        guard let stage else { return }
        self.stage = nil
        turn?.record(stage.category, name: stage.name, outcome: outcome, started: stage.start)
    }

    private func startedPlayback(_ provider: String, at time: TurnTrace.Instant) {
        guard let queued, queued.provider == provider else { return }
        self.queued = nil
        turn?.record("tts_queue", name: provider, outcome: "started", started: queued.start, ended: time)
        playing = (provider, time)
        turn?.firstPlayback(at: time)
        if firstAudioMs == nil, let speechRequested {
            firstAudioMs = Int(TurnTrace.milliseconds(from: speechRequested, to: time))
        }
    }

    private func endPlayback(_ outcome: String, at time: TurnTrace.Instant = TurnTrace.clock.now) {
        if let playing {
            turn?.record("tts_playback", name: playing.provider, outcome: outcome, started: playing.start, ended: time)
        }
        if let queued {
            let startUnobserved = outcome == "completed"
            turn?.record("tts_queue", name: queued.provider, outcome: startUnobserved ? "start_unobserved" : outcome,
                         started: queued.start, ended: startUnobserved ? nil : time)
            if startUnobserved {
                turn?.record("tts_playback", name: queued.provider, outcome: outcome, started: time, ended: nil)
            }
        }
        playing = nil
        queued = nil
    }

    private func finishDelivery(_ outcome: String, at time: TurnTrace.Instant = TurnTrace.clock.now) {
        endStage(outcome)
        endPlayback(outcome, at: time)
        if let speechRequested {
            turn?.finishAudio(outcome)
            turn?.record("tts_delivery", name: "speech", outcome: outcome, started: speechRequested, ended: time)
        }
        speechRequested = nil
        isSpeaking = false
        playbackTask = nil
        turn = nil
        let completion = onFinished
        onFinished = nil
        completion?()
    }

    private func play(_ samples: [Float], pitchCents: Float, id: UUID) async throws {
        try Task.checkCancellation()
        try configureAudioSession()
        let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1)!
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
              let channel = buffer.floatChannelData?[0] else { throw CocoaError(.coderInvalidValue) }
        buffer.frameLength = buffer.frameCapacity
        samples.withUnsafeBufferPointer { source in channel.update(from: source.baseAddress!, count: source.count) }
        pitch.pitch = pitchCents
        pitch.rate = 1 // Kokoro's speed input controls duration; this unit only adjusts pitch.
        try audioEngine.start()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            playbackCompletion = continuation
            let segment = UUID()
            bufferID = segment
            queued = ("kokoro", TurnTrace.clock.now)
            player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                guard let self else { return }
                Task { @MainActor [weak self] in
                    guard let self, self.operationID == id, self.bufferID == segment else { return }
                    self.renderMonitor?.cancel()
                    self.renderMonitor = nil
                    self.bufferID = nil
                    self.endPlayback("completed")
                    self.player.stop()
                    let completion = self.playbackCompletion
                    self.playbackCompletion = nil
                    completion?.resume()
                }
            }
            player.play()
            renderMonitor = Task { [weak self] in
                while !Task.isCancelled {
                    guard let self, self.operationID == id, self.bufferID == segment else { return }
                    if self.player.isPlaying, let renderTime = self.player.lastRenderTime,
                       let playerTime = self.player.playerTime(forNodeTime: renderTime), playerTime.sampleTime > 0 {
                        self.startedPlayback("kokoro", at: TurnTrace.clock.now)
                        return
                    }
                    try? await Task.sleep(for: .milliseconds(5))
                }
            }
        }
    }

    private func speakApple(_ text: String, mood: TurnMood, gender: VoiceGender, language: String, reason: String, displayReason: String) {
        let now = TurnTrace.clock.now
        turn?.record("tts_fallback", name: "apple", outcome: reason, started: now, ended: now)
        do { try configureAudioSession() }
        catch {
            playbackStatus = "Audio unavailable: \(error.localizedDescription)"
            finishDelivery("audio_session_unavailable")
            return
        }
        playbackStatus = "Apple fallback — \(displayReason)"
        let voices = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix(String(language.prefix(2))) }
        let requested: AVSpeechSynthesisVoiceGender = gender == .male ? .male : (gender == .female ? .female : .unspecified)
        let voice = voices.sorted {
            func rank(_ voice: AVSpeechSynthesisVoice) -> Int {
                (voice.gender == requested ? 10 : 0) + (voice.quality == .premium ? 2 : (voice.quality == .enhanced ? 1 : 0))
            }
            if rank($0) != rank($1) { return rank($0) > rank($1) }
            return $0.identifier < $1.identifier
        }.first ?? AVSpeechSynthesisVoice(language: language)
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = voice
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate * mood.prosody.speed
        utterance.pitchMultiplier = pow(2, mood.prosody.pitchCents / 1200)
        appleUtterance = utterance
        queued = ("apple", TurnTrace.clock.now)
        synth.speak(utterance)
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        let observed = TurnTrace.clock.now
        let identity = UtteranceIdentity(utterance: utterance)
        Task { @MainActor [weak self] in
            guard let self, self.appleUtterance.map(ObjectIdentifier.init) == identity.id else { return }
            self.startedPlayback("apple", at: observed)
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let observed = TurnTrace.clock.now
        let identity = UtteranceIdentity(utterance: utterance)
        Task { @MainActor [weak self] in self?.finishApple(identity.id, outcome: "completed", at: observed) }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        let observed = TurnTrace.clock.now
        let identity = UtteranceIdentity(utterance: utterance)
        Task { @MainActor [weak self] in self?.finishApple(identity.id, outcome: "interrupted", at: observed) }
    }

    private func finishApple(_ id: ObjectIdentifier, outcome: String, at time: TurnTrace.Instant) {
        guard appleUtterance.map(ObjectIdentifier.init) == id else { return }
        appleUtterance = nil
        finishDelivery(outcome, at: time)
    }
}
