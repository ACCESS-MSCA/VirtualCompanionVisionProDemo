import AVFoundation
internal import Combine
import NaturalLanguage
import MovioVoiceRuntime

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
    private var appleUtterances: Set<ObjectIdentifier> = []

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

    func speak(_ text: String, mood: TurnMood, gender: VoiceGender) {
        stop()
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let id = operationID
        let started = ProcessInfo.processInfo.systemUptime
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
                                reason: "Kokoro prototype supports English")
                return
            }
            for index in sentences.indices {
                guard self.operationID == id, !Task.isCancelled else { return }
                do {
                    self.playbackStatus = "Kokoro — preparing speech"
                    let samples = try await self.kokoro.synthesize(sentences[index],
                        voice: gender == .male ? "am_michael" : "af_heart", speed: mood.prosody.speed)
                    try Task.checkCancellation()
                    guard self.operationID == id else { return }
                    self.modelStatus = "Kokoro ready — on-device"
                    self.playbackStatus = "Kokoro — on-device playback"
                    if self.firstAudioMs == nil {
                        self.firstAudioMs = Int((ProcessInfo.processInfo.systemUptime - started) * 1000)
                    }
                    try await self.play(samples, pitchCents: mood.prosody.pitchCents, id: id)
                } catch is CancellationError { return }
                catch {
                    guard self.operationID == id, !Task.isCancelled else { return }
                    self.speakApple(sentences[index...].joined(separator: " "), mood: mood, gender: gender,
                                    language: "en-GB", reason: error.localizedDescription)
                    return
                }
            }
            guard self.operationID == id else { return }
            self.isSpeaking = false
            self.playbackStatus = "Kokoro — finished"
            self.playbackTask = nil
        }
    }

    func stop() {
        operationID = UUID()
        playbackTask?.cancel()
        playbackTask = nil
        player.stop()
        audioEngine.stop()
        let completion = playbackCompletion
        playbackCompletion = nil
        completion?.resume(throwing: CancellationError())
        appleUtterances.removeAll()
        synth.stopSpeaking(at: .immediate)
        isSpeaking = false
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
            player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                Task { @MainActor in
                    guard let self, self.operationID == id else { return }
                    let completion = self.playbackCompletion
                    self.playbackCompletion = nil
                    completion?.resume()
                }
            }
            player.play()
        }
    }

    private func speakApple(_ text: String, mood: TurnMood, gender: VoiceGender, language: String, reason: String) {
        do { try configureAudioSession() }
        catch {
            playbackStatus = "Audio unavailable: \(error.localizedDescription)"
            isSpeaking = false
            return
        }
        playbackStatus = "Apple fallback — \(reason)"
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
        appleUtterances.insert(ObjectIdentifier(utterance))
        synth.speak(utterance)
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let identifier = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in self?.finishApple(identifier) }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        let identifier = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in self?.finishApple(identifier) }
    }

    private func finishApple(_ identifier: ObjectIdentifier) {
        guard appleUtterances.remove(identifier) != nil else { return }
        if appleUtterances.isEmpty { isSpeaking = false; playbackTask = nil }
    }
}
