//
//  ContentView.swift
//  va
//
//  Created by Kyriakos Georgiou on 19/08/2025.
//

import SwiftUI
import AVFoundation
#if os(visionOS)
import AVFAudio
#endif
import Speech   // STT (Speech-to-Text)
import PhotosUI   // for picking a screenshot from Photos
import ImageIO      // for downscaling/compressing screenshots before upload
import UniformTypeIdentifiers   // for UTType.jpeg identifier
import CoreGraphics
import MovioVoiceRuntime
import MovioAgent
internal import Combine

// MARK: - Network Metrics
struct AIRequestMetric {
    let provider: String
    let route: String
    let ttftMs: Int
    let totalMs: Int
    let bytes: Int
    let statusCode: Int?

    var debugLine: String {
        "[AI_METRIC] provider=\(provider) route=\(route) ttft_ms=\(ttftMs) total_ms=\(totalMs) bytes=\(bytes) status=\(statusCode ?? -1)"
    }

    var unityJSON: String {
        let statusValue = statusCode.map(String.init) ?? "null"
        return "{\"provider\":\"\(provider)\",\"route\":\"\(route)\",\"ttft_ms\":\(ttftMs),\"total_ms\":\(totalMs),\"bytes\":\(bytes),\"status_code\":\(statusValue)}"
    }
}

final class AIRequestMetricsCenter {
    static let shared = AIRequestMetricsCenter()
    var onMetric: ((AIRequestMetric) -> Void)?

    private init() {}

    func emit(_ metric: AIRequestMetric) {
        print(metric.debugLine)
        onMetric?(metric)
    }
}

@discardableResult
fileprivate func timedData(for req: URLRequest,
                           provider: String,
                           route: String) async throws -> (Data, URLResponse, AIRequestMetric) {
    let started = Date()
    let (data, resp) = try await URLSession.shared.data(for: req)
    let elapsedMs = Int(Date().timeIntervalSince(started) * 1000)
    let status = (resp as? HTTPURLResponse)?.statusCode
    let metric = AIRequestMetric(provider: provider,
                                 route: route,
                                 ttftMs: elapsedMs,
                                 totalMs: elapsedMs,
                                 bytes: data.count,
                                 statusCode: status)
    AIRequestMetricsCenter.shared.emit(metric)
    return (data, resp, metric)
}

func mcRequestMicPermission(_ handler: @escaping (Bool) -> Void) {
    // visionOS: use AVAudioApplication instead of AVAudioSession
    AVAudioApplication.requestRecordPermission(completionHandler: handler)
}

/// Handles microphone capture + on-device Speech framework recognition.
/// Produces partial transcripts, stops automatically after brief silence, and emits a final text callback.
final class SpeechToTextManager: NSObject, ObservableObject {
    @Published var isListening = false
    @Published var partialText: String = ""            // live transcript for UI (optional)
    var onFinal: ((String) -> Void)?                   // callback for the final text
    var onPartial: ((String) -> Void)?                 // callback for partial recognition
    var onError: ((String) -> Void)?                   // callback for errors (permissions, session, recognizer, etc.)

    private var recognizer: SFSpeechRecognizer?
    private let audioEngine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var silenceTimer: Timer?

    override init() {
        super.init()
        // Use the system default locale so we match whatever on-device assets are installed.
        // This avoids failing when a specific locale (for example en-GB) does not have local speech models.
        let rec = SFSpeechRecognizer()
        rec?.delegate = self
        self.recognizer = rec
    }

    /// Ask for both speech recognition and microphone permissions.
    /// Ask for both speech recognition and microphone permissions.
    func ensureAuthorization(_ completion: @escaping (Bool) -> Void) {
        SFSpeechRecognizer.requestAuthorization { status in
            let speechOK = (status == .authorized)

            mcRequestMicPermission { micOK in
                DispatchQueue.main.async {
                    if !(speechOK && micOK) {
                        let msg = !speechOK
                            ? "Speech recognition permission denied."
                            : "Microphone permission denied."
                        self.onError?(msg)
                    }
                    completion(speechOK && micOK)
                }
            }
        }
    }

    /// Begin listening and streaming audio into the recognizer.
    /// Automatically stops after `seconds` of inactivity.
    func startListening(autoStopAfterSilence seconds: TimeInterval = 1.2) throws {
        guard task == nil, !audioEngine.isRunning else { return }
        partialText = ""

        // Ensure recognizer exists and is available for this locale/device
        guard let recognizer else {
            onError?("Speech recognizer not available for this locale.")
            return
        }
        guard recognizer.isAvailable else {
            onError?("Speech recognizer is currently unavailable.")
            return
        }

        // Create the streaming request (report partial results for live UI)
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
#if os(visionOS) && !targetEnvironment(simulator)
        // On visionOS hardware, Apple requires on-device models; request on-device recognition explicitly.
        req.requiresOnDeviceRecognition = true
#endif
        self.request = req

        // Install a tap on the input node
        let input = audioEngine.inputNode
        let format = input.outputFormat(forBus: 0)
        audioEngine.stop()
        audioEngine.reset()
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            self?.request?.append(buffer)
        }

        audioEngine.prepare()
        do {
            try audioEngine.start()
        } catch {
            onError?("Audio engine failed to start: \(error.localizedDescription)")
            return
        }
        DispatchQueue.main.async { self.isListening = true }
        print("STT: Listening started")

        // Start recognition task
        task = recognizer.recognitionTask(with: req) { [weak self] result, error in
            guard let self = self else { return }
            if let res = result {
                let text = res.bestTranscription.formattedString
                DispatchQueue.main.async {
                    self.partialText = text
                    self.onPartial?(text)
                }
                self.resetSilenceTimer(seconds)
                if res.isFinal {

                    self.finish(final: text)
                }
            }
            if let e = error {
                let lower = e.localizedDescription.lowercased()
                // Ignore expected cancellations when we stop listening ourselves
                if lower.contains("canceled") || lower.contains("cancelled") {
                    print("STT: Recognition canceled (expected on stop)")
                } else if lower.contains("failed to access assets") {
                    print("STT: On-device speech assets not available on this device/simulator.")
#if targetEnvironment(simulator)
                    self.onError?("Speech recognition assets are not available in the simulator. Please test on a real device.")
#else
                    self.onError?("Speech recognition assets are not available for this language. Check on-device speech settings.")
#endif
                } else {
                    print("STT: Recognition error:", e.localizedDescription)
                    self.onError?("Recognition error: \(e.localizedDescription)")
                }
                self.finish(final: nil)
            }
        }

        // Kick off silence timer
        resetSilenceTimer(seconds)
    }

    func stopListening(finalize: Bool = true) {
        if finalize,
           !partialText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            finish(final: partialText)
        } else {
            finish(final: nil)
        }
    }

    // MARK: - Internals
    private func finish(final text: String?) {
        print("STT: Finishing (final=\(text != nil))")
        silenceTimer?.invalidate(); silenceTimer = nil
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        request?.endAudio()
        task?.cancel()
        task = nil
        request = nil
        let shouldEmit = isListening
        DispatchQueue.main.async {
            self.isListening = false
            if let t = text, shouldEmit {
                self.onFinal?(t)
            }
        }
    }

    private func resetSilenceTimer(_ seconds: TimeInterval) {
        silenceTimer?.invalidate()
        silenceTimer = Timer.scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in
            self?.stopListening(finalize: true)
        }
    }
}

extension SpeechToTextManager: SFSpeechRecognizerDelegate {}

// MARK: - Mood steering (manual selection)
typealias MoodTag = TurnMood

enum VoiceGender: String, CaseIterable, Identifiable {
    case male, female, neutral
    var id: String { rawValue }
}

// MARK: - UI
struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase
    private var hasImageInput: Bool {
        return selectedImageData != nil || !imageURLText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var canSend: Bool {
        !isSending && !stt.isListening && !showServiceSettings && !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
        hasImageInput
    }

    @State private var apiKey: String = ProcessInfo.processInfo.environment["NVIDIA_API_KEY"] ?? ProcessInfo.processInfo.environment["MOVIO_NVIDIA_API_KEY"] ?? ""          // Session-only configuration; never persisted.
    @State private var tavilyKey: String = ProcessInfo.processInfo.environment["MOVIO_TAVILY_API_KEY"] ?? ""
    @State private var userInput: String = ""
    @State private var messages: [ChatMessage] = []
    @State private var evidence: [Evidence] = []
    @State private var executionTrace: [ExecutionTrace] = []
    @State private var frameLoadedAt: Date?
    @State private var isSending = false
    @State private var errorText: String?
    @StateObject private var speech = SpeechManager()
    @State private var lastSpoken: String? = nil
    @StateObject private var stt = SpeechToTextManager()   // on-device STT
    // Manual mood selection for research/tests
    @State private var selectedMood: MoodTag = .neutral
    @State private var manualMood: MoodTag? = nil
    @State private var classifier = MoodClassifier()
    @State private var moodStatus = "Mood model will download at startup"
    @AppStorage("movio.automaticMoodEnabled") private var automaticMoodEnabled = true
    @State private var moodSummary = "Automatic — neutral until the local model is ready"
    @State private var preparingModels = false
    @State private var responseTask: Task<Void, Never>?
    @State private var activeTurnID = UUID()
    @State private var activeMicrophoneID = UUID()
    @State private var selectedVoiceGender: VoiceGender = .neutral
    @FocusState private var promptFocused: Bool
    @FocusState private var urlFocused: Bool

    @State private var selectedItem: PhotosPickerItem? = nil
    @State private var selectedImageData: Data? = nil
    @State private var imageURLText: String = ""
    // Shows which engine handled the last turn
    @State private var activeEngine: String?
    @State private var showServiceSettings = false


    // Only show user/assistant bubbles in the UI
    private var visibleMessages: [ChatMessage] {
        messages.filter { $0.role != "system" }
    }

    // MARK: - Settings

    private func credentialField(_ label: String, value: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label).font(.subheadline)
            SecureField("Paste your key", text: value)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled(true)
                .accessibilityLabel(label)
        }
    }

    private var serviceSettings: some View {
        NavigationStack {
            Form {
                Section {
                    credentialField("NVIDIA API key · required for conversation", value: $apiKey)
                    credentialField("Tavily API key · required for web search", value: $tavilyKey)
                } header: {
                    Text("Your API keys")
                } footer: {
                    Text("Keys are hidden while you type and kept only for this app session. Xcode environment variables can also supply them. These services run remotely.")
                }
                Toggle("Automatic mood estimation", isOn: $automaticMoodEnabled)
                Section {
                    Button("Clear keys from this session", role: .destructive) {
                        apiKey = ""; tavilyKey = ""
                    }
                }
            }
            .navigationTitle("Service settings")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        apiKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
                        tavilyKey = tavilyKey.trimmingCharacters(in: .whitespacesAndNewlines)
                        showServiceSettings = false
                    }
                }
            }
        }
        .frame(minWidth: 520, minHeight: 560)
    }

    @ViewBuilder
    private var evidencePanel: some View {
            if !evidence.isEmpty || !executionTrace.isEmpty {
                DisclosureGroup("Evidence and tool activity") {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(Array(evidence.enumerated()), id: \.offset) { _, item in
                                Text(item.reference + " · " + item.title).font(.caption).bold()
                                Text(item.excerpt).font(.caption)
                                if let raw = item.url, let url = URL(string: raw),
                                   ["https", "http"].contains(url.scheme?.lowercased() ?? "") {
                                    Link("Open source", destination: url).font(.caption)
                                }
                            }
                            ForEach(Array(executionTrace.enumerated()), id: \.offset) { _, entry in
                                Text("\(entry.tool) · \(entry.outcome) · \(entry.milliseconds) ms")
                                    .font(.caption2)
                                if let arguments = entry.arguments { Text(arguments).font(.caption2) }
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }.frame(maxHeight: 160)
                }
            }
    }

    var body: some View {
        VStack(spacing: 16) {
            HStack {
                Text("Hello, I’m Movio — have any questions I can answer?")
                    .font(.footnote).foregroundStyle(.secondary)
                Spacer()
                Button { showServiceSettings = true } label: {
                    Label("Settings", systemImage: "gearshape")
                }
                .disabled(isSending || stt.isListening)
            }
            if apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Text("Open Settings to add your NVIDIA API key and start a conversation.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let engine = activeEngine {
                HStack {
                    Spacer()
                    Label(engine, systemImage: "bolt.horizontal.circle")
                        .font(.caption2)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(Color.green.opacity(0.12)))
                        .foregroundStyle(.green)
                }
            }
            
            HStack(spacing: 12) {
                Text("Mood:").font(.caption).foregroundStyle(.secondary)
                Menu {
                    Button("Automatic (on-device model)") {
                        manualMood = nil
                        selectedMood = .neutral
                        moodSummary = "Automatic — inferred on the next turn"
                    }
                    ForEach(MoodTag.allCases) { mood in
                        Button(mood.rawValue.capitalized) {
                            manualMood = mood
                            selectedMood = mood
                            moodSummary = "Manual preference: " + mood.rawValue
                        }
                    }
                } label: {
                    Label(manualMood.map { $0.rawValue.capitalized } ?? "Automatic", systemImage: "face.smiling")
                }
                .disabled(isSending)
                Menu {
                    ForEach(VoiceGender.allCases) { gender in
                        Button(gender.rawValue.capitalized) { selectedVoiceGender = gender }
                    }
                } label: {
                    Label(selectedVoiceGender.rawValue.capitalized, systemImage: "speaker.wave.2")
                }
                Button(preparingModels ? "Preparing models…" : "Retry / load models") {
                    Task { await prepareLocalModels() }
                }
                .disabled(preparingModels)
                Button("Test local voice") { testLocalVoice() }
                    .disabled(isSending || stt.isListening)
                Spacer()
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(speech.modelStatus)
                Text(moodStatus)
                Text(moodSummary)
                Text(speech.playbackStatus + (speech.firstAudioMs.map { " · audio scheduled after \($0) ms" } ?? ""))
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading)

            // Conversation view (auto-scroll; hide system messages)
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(visibleMessages) { msg in
                            HStack(alignment: .top) {
                                Text(msg.role.capitalized + ":")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 80, alignment: .trailing)
                                Text(msg.content)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .id(msg.id)
                            .padding(8)
                            .background(msg.role == "assistant" ? Color.gray.opacity(0.15) : .clear)
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                        }
                    }
                    .padding(.vertical, 4)
                }
                .onAppear {
                    if let last = visibleMessages.last {
                        DispatchQueue.main.async {
                            proxy.scrollTo(last.id, anchor: .bottom)
                        }
                    }
                }
                .onChange(of: messages.count) { _, _ in
                    if let last = visibleMessages.last {
                        withAnimation {
                            proxy.scrollTo(last.id, anchor: .bottom)
                        }
                    }
                }
            }

            // Input + buttons (now with mic for push-to-talk)
            HStack {
                // Mic: tap to start/stop listening
                Button {
                    Task { await toggleMic() }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: stt.isListening ? "mic.fill" : "mic")
                        Text(stt.isListening ? "Stop" : "Speak")
                    }
                }
                .buttonStyle(.bordered)
                .disabled(isSending)
                .accessibilityLabel(stt.isListening ? "Stop listening" : "Start listening")

                // Screenshot picker (PhotosPicker)
                PhotosPicker(selection: $selectedItem, matching: .images) {
                    Label(selectedImageData == nil ? "Screenshot" : "Screenshot ✓", systemImage: "photo")
                }
                .onChange(of: selectedItem) { _, newItem in
                    Task {
                        if let data = try? await newItem?.loadTransferable(type: Data.self) {
                            selectedImageData = data
                            frameLoadedAt = Date()
                        } else {
                            selectedImageData = nil
                        }
                    }
                }

                // Required image: either a screenshot attachment or an image URL
                TextField("Image URL (or attach a screenshot)", text: $imageURLText)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled(true)
                    .keyboardType(.URL)
                    .frame(minWidth: 180)
                    .padding()
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(.secondary))
                    .focused($urlFocused)

                // Live text (we also show partial transcript while listening)
                TextField("Type your prompt…", text: $userInput, axis: .vertical)
                    .lineLimit(1...4)
                    .padding()
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(.secondary))
                    .focused($promptFocused)
                // Swift controls execution; Nemotron proposes evidence tools as needed.
                Button {
                    startResponse()
                } label: {
                    if isSending { ProgressView() } else { Text("Send") }
                }
                .buttonStyle(.borderedProminent)
                .disabled(!canSend)
            }

         

            // Listening badge (shows only while mic is active)
            if stt.isListening {
                Label("Listening… (auto-stops on pause)", systemImage: "waveform")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }

            evidencePanel

            HStack {
                Button("Clear Conversation") {
                    cancelResponse()
                    selectedMood = manualMood ?? .neutral
                    messages = []
                    evidence = []
                    executionTrace = []
                    lastSpoken = nil
                    imageURLText = ""
                }
                .buttonStyle(.bordered)

                Button("Repeat last answer") {
                    if let last = lastSpoken {
                        speech.stop()
                        speakAnswer(last)
                    }
                }
                .buttonStyle(.bordered)
                .disabled(lastSpoken == nil)

                Button("Stop") {
                    cancelResponse()
                }
                .buttonStyle(.bordered)
                .disabled(!speech.isSpeaking && !isSending)

                Spacer()

                if let e = errorText {
                    Text(e).foregroundStyle(.red).font(.footnote)
                }
            }
        }
        .padding(24)
        .sheet(isPresented: $showServiceSettings) { serviceSettings }
        .task { await prepareLocalModels() }
        .onDisappear { cancelResponse() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { cancelResponse() }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { event in
            if let type = event.userInfo?[AVAudioSessionInterruptionTypeKey] as? NSNumber,
               type.uintValue == AVAudioSession.InterruptionType.began.rawValue {
                cancelResponse()
            }
        }
    }

    @MainActor
    private func prepareLocalModels() async {
        guard !preparingModels else { return }
        preparingModels = true
        defer { preparingModels = false }
        async let speechPreparation: Void = speech.prepare()
        do {
            try await classifier.prepare { message in
                await MainActor.run { moodStatus = message }
            }
        } catch {
            moodStatus = "Mood model unavailable: \(error.localizedDescription). Using neutral."
        }
        await speechPreparation
    }

    @MainActor
    private func startResponse() {
        guard !isSending, !showServiceSettings else { return }
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            errorText = "Open Settings and add your NVIDIA API key. Your question is still in the input field."
            return
        }
        guard hasImageInput else {
            errorText = "Attach a screenshot or enter an image URL before sending. Your question is still in the input field."
            return
        }
        activeTurnID = UUID()
        responseTask = Task { await send() }
    }

    @MainActor
    private func updateTurnMood(_ text: String, turnID: UUID) async -> Bool {
        if let manualMood {
            selectedMood = manualMood
            moodSummary = "Manual preference: " + manualMood.rawValue
        } else if automaticMoodEnabled {
            let decision = await classifier.classify(text)
            guard !Task.isCancelled, activeTurnID == turnID else { return false }
            selectedMood = decision.mood
            let top = decision.scores.sorted { $0.value > $1.value }.prefix(3)
                .map { "\($0.key): \(Int($0.value * 100))%" }.joined(separator: ", ")
            moodSummary = "Tentative: \(decision.mood.rawValue) · \(decision.reason) · \(decision.elapsedMs) ms" + (top.isEmpty ? "" : " · " + top)
        }

        if manualMood == nil && !automaticMoodEnabled {
            selectedMood = .neutral
            moodSummary = "Automatic mood estimation is off"
        }
        return !Task.isCancelled && activeTurnID == turnID
    }

    @MainActor
    private func testLocalVoice() {
        guard !isSending else { return }
        activeTurnID = UUID()
        let turnID = activeTurnID
        let prompt = userInput.trimmingCharacters(in: .whitespacesAndNewlines)
        responseTask = Task {
            isSending = true
            defer { if activeTurnID == turnID { isSending = false; responseTask = nil } }
            speech.stop()
            guard await updateTurnMood(prompt, turnID: turnID) else { return }
            speech.speak("Hello, I’m Movio. We can take this one step at a time. What would you like to explore?",
                         mood: selectedMood, gender: selectedVoiceGender)
        }
    }

    @MainActor
    private func cancelResponse() {
        activeTurnID = UUID()
        activeMicrophoneID = UUID()
        responseTask?.cancel()
        responseTask = nil
        speech.stop()
        if stt.isListening { stt.stopListening(finalize: false) }
        isSending = false
    }

    // Fetch a remote image and return (rawData, mime). We accept only https and image/* responses.
    private func fetchImageFromURL(_ urlString: String,
                                   maxDownloadBytes: Int = 8_000_000,
                                   timeout: TimeInterval = 15) async throws -> (Data, String) {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed), ["https"].contains(url.scheme?.lowercased() ?? "") else {
            throw NSError(domain: "Movio", code: 400, userInfo: [NSLocalizedDescriptionKey: "Only https image URLs are supported."])
        }
        var req = URLRequest(url: url, timeoutInterval: timeout)
        req.setValue("Mozilla/5.0 (Movio-Swift)", forHTTPHeaderField: "User-Agent")
        req.setValue("image/avif,image/webp,image/apng,image/*,*/*;q=0.8", forHTTPHeaderField: "Accept")

        let (data, resp, metric) = try await timedData(for: req, provider: "RemoteImage", route: "GET image")
        print("URL fetch ms:", metric.totalMs, "bytes:", data.count)

        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else { throw AgentError.unavailable }
        let len = resp.expectedContentLength
        if data.count > maxDownloadBytes || (len > 0 && len > maxDownloadBytes) {
            throw NSError(domain: "Movio", code: 413, userInfo: [NSLocalizedDescriptionKey: "Image too large (Content-Length)." ])
        }
        if data.count == 0 {
            throw NSError(domain: "Movio", code: 404, userInfo: [NSLocalizedDescriptionKey: "Empty response from URL."])
        }

        var mime = (resp.mimeType ?? "").lowercased()
        if !mime.hasPrefix("image/") {
            // Sniff via CGImageSource
            if let src = CGImageSourceCreateWithData(data as CFData, nil),
               let uti = CGImageSourceGetType(src) {
                if let ut = UTType(uti as String) {
                    if ut.conforms(to: .jpeg) { mime = "image/jpeg" }
                    else if ut.conforms(to: .png) { mime = "image/png" }
                    else if ut.conforms(to: .gif) { mime = "image/gif" }
                    else { mime = "image/jpeg" }
                } else {
                    // Fallback when the identifier cannot be mapped to UTType
                    mime = "image/jpeg"
                }
            } else {
                throw NSError(domain: "Movio", code: 415, userInfo: [NSLocalizedDescriptionKey: "URL did not return an image."])
            }
        }
        return (data, mime)
    }

    // DRY: append assistant message and speak it
    private func showAndSpeak(_ text: String) {
        guard !Task.isCancelled else { return }
        messages.append(.init(role: "assistant", content: text))
        speakAnswer(text)
    }

    private func extractSpeakable(from full: String) -> String {
        var text = full
        // Normalize line endings
        text = text.replacingOccurrences(of: "\r\n", with: "\n")
                   .replacingOccurrences(of: "\r", with: "\n")

        // If a Fun fact line exists, keep through that line and drop the rest
        if let fun = text.range(of: "(?im)^\\n?\\s*fun\\s*fact\\s*:\\s*.*$", options: .regularExpression) {
            let afterFun = text[fun.upperBound...]
            if let nextBreak = afterFun.firstIndex(of: "\n") {
                return String(text[..<nextBreak]).trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                return text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        // Otherwise cut before common source/reference sections or first naked URL line
        let patterns = [
            #"(?im)\n\s*\*\*sources\*\*"#,
            #"(?im)\n\s*sources\s*:"#,
            #"(?im)\n\s*sources\b"#,
            #"(?im)\n\s*references\b"#,
            #"(?im)\n\s*citations\b"#,
            #"(?im)\n\s*further\s*reading\b"#,
            #"(?im)\n\s*links\b"#
        ]
        var cut: String.Index? = nil
        for p in patterns {
            if let r = text.range(of: p, options: .regularExpression) {
                cut = (cut == nil || r.lowerBound < cut!) ? r.lowerBound : cut
            }
        }
        if let urlRange = text.range(of: #"(?m)^[ \t]*https?://\S+.*$"#, options: .regularExpression) {
            cut = (cut == nil || urlRange.lowerBound < cut!) ? urlRange.lowerBound : cut
        }
        let head = cut.map { String(text[..<$0]) } ?? text
        return head.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func sanitizeForSpeech(_ text: String) -> String {
        var s = text
        s = s.replacingOccurrences(of: #"[\[【](?:local|web|frame):[^\]】]+[\]】]"#, with: "", options: .regularExpression)
        // Strip common markdown emphasis/backticks
        s = s.replacingOccurrences(of: #"(\*\*|__)(.*?)\1"#, with: "$2", options: .regularExpression)
        s = s.replacingOccurrences(of: #"`([^`]+)`"#, with: "$1", options: .regularExpression)
        // Replace URLs with a neutral token
        s = s.replacingOccurrences(of: #"https?://\S+"#, with: "(link)", options: .regularExpression)
        // Remove bullet markers at line starts
        s = s.replacingOccurrences(of: #"(?m)^\s*[-•]\s*"#, with: "", options: .regularExpression)
        // Collapse excessive whitespace
        s = s.replacingOccurrences(of: #"\s{2,}"#, with: " ", options: .regularExpression)
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    @MainActor
    private func speakAnswer(_ text: String) {
        guard !Task.isCancelled else { return }
        let speakable = sanitizeForSpeech(extractSpeakable(from: text))
        guard !speakable.isEmpty else { return }
        lastSpoken = speakable
        speech.speak(speakable, mood: selectedMood, gender: selectedVoiceGender)
    }

    /// Toggle push-to-talk mic:
    /// - Start: stop TTS, request permissions, switch audio session to playAndRecord, start STT.
    /// - Stop: stop STT and restore playback session. On final text, auto-send.
    @MainActor
    private func toggleMic() async {
        // If we are currently listening, stop and finalize.
        if stt.isListening {
            stt.stopListening(finalize: true)
            // Restore playback session for TTS
            try? speech.configureAudioSession()
            return
        }

        // Resign focus from text fields to avoid RTI focus churn
        promptFocused = false
        urlFocused = false

        // Interrupt any ongoing speech to avoid echo
        speech.stop()

        // Ask for authorization
        let microphoneID = UUID()
        activeMicrophoneID = microphoneID
        stt.ensureAuthorization { granted in
            guard self.activeMicrophoneID == microphoneID else { return }
            guard granted else {
                self.errorText = "Microphone/Speech permission is required."
                return
            }
            do {
                try self.speech.configureAudioSession()
            } catch {
                self.errorText = "Audio session error: \(error.localizedDescription)"
                return
            }

            // On final transcript: populate field, stop STT, restore playback, auto-send.
            self.stt.onFinal = { finalText in
                DispatchQueue.main.async {
                    guard self.activeMicrophoneID == microphoneID else { return }
                    self.userInput = finalText
                    // Return to playback for TTS
                    try? self.speech.configureAudioSession()
                    // Auto-send if we have something
                    if !self.userInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        self.startResponse()
                    }
                }
            }
            self.stt.onPartial = { live in
                DispatchQueue.main.async {
                    guard self.activeMicrophoneID == microphoneID else { return }
                    self.userInput = live
                }
            }
            self.stt.onError = { message in
                DispatchQueue.main.async {
                    guard self.activeMicrophoneID == microphoneID else { return }
                    self.errorText = message
                    if self.stt.isListening {
                        self.stt.stopListening(finalize: false)
                    }
                    // Return to playback session for TTS
                    try? self.speech.configureAudioSession()
                }
            }

            do {
                try self.stt.startListening(autoStopAfterSilence: 1.8)
            } catch {
                self.errorText = "Could not start microphone: \(error.localizedDescription)"
                // Ensure we return to playback mode
                try? self.speech.configureAudioSession()
            }
        }
    }

    /// Downscale and compress image data for VLM upload.
    /// Returns (optimizedData, mime). We always output JPEG to keep payloads small.
    private func prepareImageForVLM(_ data: Data,
                                    maxPixel: CGFloat = 1280,
                                    targetMaxBytes: Int = 3_000_000,
                                    quality: CGFloat = 0.7) -> (Data, String)? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        // Iteratively reduce the longest side until under size budget or floor.
        var pixel: CGFloat = maxPixel
        var lastGood: Data? = nil

        while pixel >= 640 {
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: Int(pixel),
                kCGImageSourceCreateThumbnailWithTransform: true
            ]
            guard let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { break }

            let out = NSMutableData()
            guard let dest = CGImageDestinationCreateWithData(out, UTType.jpeg.identifier as CFString, 1, nil) else { break }
            let destOpts: [CFString: Any] = [ kCGImageDestinationLossyCompressionQuality: quality ]
            CGImageDestinationAddImage(dest, thumb, destOpts as CFDictionary)
            guard CGImageDestinationFinalize(dest) else { break }

            let result = out as Data
            if result.count <= targetMaxBytes {
                return (result, "image/jpeg")
            } else {
                lastGood = result
                pixel *= 0.75  // reduce and try again
            }
        }
        if let last = lastGood { return (last, "image/jpeg") }
        return nil
    }

    // MARK: - V0.3 Swift harness and Nemotron orchestration
    @MainActor
    private func send() async {
        guard !isSending else { return }
        let turnID = activeTurnID
        isSending = true
        defer { if activeTurnID == turnID { isSending = false; responseTask = nil } }
        errorText = nil
        speech.stop()
        // Snapshot input and configuration before the first suspension.
        let trimmed = userInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let prompt = trimmed.isEmpty ? "What is visible in this frame?" : trimmed
        let image = selectedImageData
        let imageURL = imageURLText.trimmingCharacters(in: .whitespacesAndNewlines)
        let loadedAt = frameLoadedAt
        let key = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let searchKey = tavilyKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let configuredSecrets = [key, searchKey].filter { !$0.isEmpty }
        let history = messages.suffix(12).map { AgentMessage(role: $0.role, content: $0.content) }
        let manual = manualMood
        let classifyMood = automaticMoodEnabled && manual == nil
        let localClassifier = classifier
        evidence = []; executionTrace = []
        activeEngine = "Nemotron Lightning · Swift-controlled tools"
        do {
            var frozen = image
            var timestamp = loadedAt
            if frozen == nil && !imageURL.isEmpty {
                do {
                    let (data, _) = try await fetchImageFromURL(imageURL)
                    frozen = data; timestamp = Date()
                } catch {
                    try Task.checkCancellation()
                    guard activeTurnID == turnID else { return }
                    errorText = "An image is required. Load a valid screenshot and try again."
                    return
                }
            }
            try Task.checkCancellation()
            guard activeTurnID == turnID else { return }
            guard let frozen, let (frameBytes, _) = prepareImageForVLM(frozen), frameBytes.count <= 3_000_000 else {
                errorText = "A valid screenshot is required for every turn."
                return
            }
            userInput = ""
            messages.append(.init(role: "user", content: prompt))
            if messages.count > 24 { messages.removeFirst(messages.count - 24) }
            let frame = FrameMetadata(timestamp: timestamp, available: true,
                                      stale: timestamp.map { Date().timeIntervalSince($0) > 120 } ?? false,
                                      timestampBasis: "attachment receipt time; original capture time unknown")
            let knowledge = try PlayKnowledge.load()
            let orchestrator = MovioOrchestrator(model: { messages in try await NvidiaAgentClient().send(messages: messages, apiKey: key, includeMood: classifyMood) })
            let moodTool: (@Sendable (String) async -> UserMood)?
            if classifyMood {
                moodTool = { text in
                    let decision = await localClassifier.classify(text)
                    return UserMood(label: decision.mood.rawValue, basis: decision.reason)
                }
            } else {
                moodTool = nil
            }
            let services = AgentServices(web: { query in
                    guard !configuredSecrets.contains(where: { query.contains($0) }) else { throw AgentError.unavailable }
                    return try await TavilySearchClient().search(query: query, apiKey: searchKey)
                },
                vision: { question in
                    return try await FrameVisionClient().inspect(image: frameBytes, question: question, frame: frame, apiKey: key)
                }, classifyMood: moodTool)
            let answer = try await AgentHarness(knowledge: knowledge, orchestrator: orchestrator, services: services, sensitiveValues: configuredSecrets)
                .run(request: prompt, history: history, frame: frame)
            guard !Task.isCancelled, activeTurnID == turnID else { return }
            selectedMood = manual ?? answer.mood.flatMap { TurnMood(rawValue: $0.label) } ?? .neutral
            moodSummary = manual.map { "Manual preference: " + $0.rawValue } ??
                answer.mood.map { "Tentative: " + $0.label + " · " + $0.basis } ??
                "Automatic mood estimation is off"
            evidence = answer.evidence
            executionTrace = answer.trace
            // The only route into speech is the final answer after checking the turn identity.
            let output = MovioTurnOutput(answer: answer, userMood: selectedMood.rawValue, moodBasis: moodSummary)
            showAndSpeak(output.text)
        } catch {
            guard !Task.isCancelled, activeTurnID == turnID else { return }
            errorText = "Movio couldn't complete this turn. Check configuration and try again."
        }
    }
}
