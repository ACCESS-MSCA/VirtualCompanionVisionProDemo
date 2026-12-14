import Foundation

public struct TraceEvent: Encodable, Sendable {
    public let category: String
    public let name: String
    public let disposition: String?
    public let outcome: String
    public let offset_ms: Double
    public let duration_ms: Double?
    public let retry: Bool?
    public let usage: TokenUsage?
    public let image_upload_bytes: Int?
}

public struct TokenUsage: Codable, Sendable {
    public let prompt_tokens: Int?
    public let completion_tokens: Int?
    public let total_tokens: Int?
}

public struct TurnTraceSnapshot: Encodable, Sendable {
    public let schema_version = 1
    public let turn_id: UUID
    public let revision: String
    public let mode: String
    public let input_modality: String
    public let mood_mode: String
    public let models: [String: String]
    public let status: String
    public let audio_status: String?
    public let timings: [String: Double]
    public let events: [TraceEvent]
    public let executed_evidence_tools: [String]
    public let evidence_tool_counts: [String: Int]
    public let mood_classification_count: Int
    public let model_attempt_count: Int
    public let retry_count: Int
    public let provider_call_counts: [String: Int]

    public func jsonLine() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self) + Data([10])
    }

    /// The caller serializes writers to a given path.
    public func appendJSONLine(to url: URL) throws {
        if !FileManager.default.fileExists(atPath: url.path) {
            _ = FileManager.default.createFile(atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: jsonLine())
    }
}

/// One recorder per accepted input. Provider context is inherited by the harness's child tasks.
public final class TurnTrace: @unchecked Sendable {
    @TaskLocal static var current: TurnTrace?
    public static let clock = ContinuousClock()
    public typealias Instant = ContinuousClock.Instant

    public let id = UUID()
    private let origin: Instant
    private let revision: String
    private let mode: String
    private let modality: String
    private let moodMode: String
    private let lock = NSLock()
    private var accepted: Instant?
    private var utteranceEnd: Instant?
    private var answerReady: Instant?
    private var timings: [String: Double] = [:]
    private var events: [TraceEvent] = []
    private var status = "pending"
    private var audioStatus: String?

    public init(inputModality: String = "text", moodMode: String = "off", mode: String = "live",
                revision: String? = nil, started: Instant = TurnTrace.clock.now) {
        origin = started
        modality = inputModality
        self.mode = mode
        self.revision = revision ?? ProcessInfo.processInfo.environment["MOVIO_REVISION"]
            ?? Bundle.main.object(forInfoDictionaryKey: "MovioRevision") as? String
            ?? Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String
            ?? "unknown"
        self.moodMode = moodMode
    }

    public static func milliseconds(from start: Instant, to end: Instant = clock.now) -> Double {
        let parts = start.duration(to: end).components
        return Double(parts.seconds) * 1000 + Double(parts.attoseconds) / 1e15
    }

    public func accept(at time: Instant = clock.now) {
        lock.withLock { accepted = time }
    }

    public func recordRecognition(listeningSince start: Instant, firstPartial: Instant?, end: Instant,
                                  source: String, finalized: Instant?) {
        lock.withLock {
            timings["stt_listening_ms"] = Self.milliseconds(from: start, to: end)
            if let firstPartial { timings["stt_first_partial_ms"] = Self.milliseconds(from: start, to: firstPartial) }
            if source == "manual_stop" || source == "silence_detection" {
                utteranceEnd = end
                if let finalized { timings["stt_utterance_end_to_final_ms"] = Self.milliseconds(from: end, to: finalized) }
            }
        }
        record("stt", name: "apple_speech_recognition", outcome: source, started: start, ended: end)
    }

    public func finish(_ result: String, answer: Bool = false, at time: Instant = clock.now) {
        lock.withLock {
            guard status == "pending" else { return }
            status = result
            guard answer, let accepted else { return }
            answerReady = time
            timings["end_to_end_ms"] = Self.milliseconds(from: accepted, to: time)
            timings["text_to_text_ms"] = timings["end_to_end_ms"]
            if let utteranceEnd {
                timings["utterance_end_to_answer_ms"] = Self.milliseconds(from: utteranceEnd, to: time)
            }
        }
    }

    public func firstPlayback(at time: Instant = clock.now) {
        lock.withLock {
            guard audioStatus == nil, timings["tts_answer_to_first_playback_ms"] == nil, let answerReady else { return }
            timings["tts_answer_to_first_playback_ms"] = Self.milliseconds(from: answerReady, to: time)
            if let utteranceEnd {
                timings["utterance_end_to_first_playback_ms"] = Self.milliseconds(from: utteranceEnd, to: time)
            }
        }
    }

    public func finishAudio(_ result: String) {
        lock.withLock {
            if audioStatus == nil { audioStatus = result }
        }
    }

    public func record(_ category: String, name: String, outcome: String, started: Instant = clock.now,
                       ended: Instant? = clock.now, disposition: String? = nil, retry: Bool? = nil,
                       usage: TokenUsage? = nil, imageBytes: Int? = nil) {
        let event = TraceEvent(category: category, name: name, disposition: disposition, outcome: outcome,
            offset_ms: Self.milliseconds(from: origin, to: started),
            duration_ms: ended.map { Self.milliseconds(from: started, to: $0) }, retry: retry, usage: usage,
            image_upload_bytes: imageBytes)
        lock.withLock { events.append(event) }
    }

    public func measure<T>(_ category: String, name: String, operation: () throws -> T) rethrows -> T {
        let started = Self.clock.now
        var outcome = "ok"
        defer { record(category, name: name, outcome: outcome, started: started) }
        do { return try operation() }
        catch {
            outcome = Self.failure(error)
            throw error
        }
    }

    public func measure<T>(_ category: String, name: String, operation: () async throws -> T) async rethrows -> T {
        let started = Self.clock.now
        var outcome = "ok"
        defer { record(category, name: name, outcome: outcome, started: started) }
        do { return try await operation() }
        catch {
            outcome = Self.failure(error)
            throw error
        }
    }

    public func snapshot() -> TurnTraceSnapshot {
        lock.withLock {
            let tools = events.filter { $0.category == "tool" && $0.disposition == "executed" }
            let mood = tools.filter { $0.name == "classify_user_mood" }.count
            let providers = events.filter { $0.category == "provider" }
            var models = mode == "offline" ? ["orchestrator": "scripted_fixture"]
                : ["lightning": NvidiaAgentClient.model, "vision": FrameVisionClient.model]
            if moodMode == "auto" { models["mood"] = "masahiroid/roberta-base-go_emotions-coreml" }
            for event in events where event.category == "tts_queue" || event.category == "tts_playback" {
                models[event.name] = event.name == "kokoro" ? "Kokoro v3" : "Apple speech"
            }
            let evidence = tools.filter { $0.name != "classify_user_mood" }
            var providerCounts = ["lightning": 0, "super_vl": 0, "tavily": 0]
            for event in providers { providerCounts[event.name, default: 0] += 1 }
            return TurnTraceSnapshot(turn_id: id, revision: revision, mode: mode, input_modality: modality,
                mood_mode: moodMode, models: models, status: status, audio_status: audioStatus, timings: timings,
                events: events.enumerated().sorted {
                    ($0.element.offset_ms, $0.offset) < ($1.element.offset_ms, $1.offset)
                }.map(\.element),
                executed_evidence_tools: Set(evidence.map(\.name)).sorted(),
                evidence_tool_counts: Dictionary(grouping: evidence, by: \.name).mapValues(\.count),
                mood_classification_count: mood,
                model_attempt_count: events.filter { $0.category == "model" }.count,
                retry_count: events.filter { $0.retry == true }.count,
                provider_call_counts: providerCounts)
        }
    }

    public static func failure(_ error: Error) -> String {
        if Task.isCancelled || error is CancellationError { return "cancelled" }
        if (error as? URLError)?.code == .timedOut { return "timeout" }
        switch error {
        case AgentError.timeout: return "timeout"
        case AgentError.http(let code): return "http_\(code)"
        case AgentError.unavailable: return "unavailable"
        case AgentError.malformedResponse, is DecodingError: return "malformed_response"
        case AgentError.imageRequired: return "image_required"
        default: return "error"
        }
    }
}

func tracedProvider<T>(_ name: String, transfer: ImageTransferMetrics? = nil,
                       operation: (inout TokenUsage?) async throws -> T) async throws -> T {
    try Task.checkCancellation()
    let started = TurnTrace.clock.now
    var usage: TokenUsage?
    var outcome = "ok"
    defer {
        TurnTrace.current?.record("provider", name: name, outcome: outcome, started: started,
                                  usage: usage, imageBytes: transfer?.confirmedImageBytes)
    }
    do { return try await operation(&usage) }
    catch {
        outcome = TurnTrace.failure(error)
        throw error
    }
}


// URLSession reports body bytes for each transaction, including redirects.
final class ImageTransferMetrics: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private let bodyBytes: Int
    private let imageBytes: Int
    private var sentFullBody = false

    init(bodyBytes: Int, imageBytes: Int) {
        self.bodyBytes = bodyBytes
        self.imageBytes = imageBytes
    }

    var confirmedImageBytes: Int? { lock.withLock { sentFullBody ? imageBytes : nil } }

    func urlSession(_ session: URLSession, task: URLSessionTask, didFinishCollecting metrics: URLSessionTaskMetrics) {
        lock.withLock {
            sentFullBody = metrics.transactionMetrics.contains { $0.countOfRequestBodyBytesSent >= bodyBytes }
        }
    }
}
