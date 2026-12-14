import Foundation

public struct ToolCall: Codable, Sendable, Equatable {
    public struct Function: Codable, Sendable, Equatable {
        public let name: String
        public let arguments: String
        public init(name: String, arguments: String) { self.name = name; self.arguments = arguments }
    }
    public let id: String
    public var type = "function"
    public let function: Function
    public init(id: String, name: String, arguments: String) {
        self.id = id; function = Function(name: name, arguments: arguments)
    }
}

public struct AgentMessage: Codable, Sendable {
    public let role: String
    public let content: String?
    public let tool_calls: [ToolCall]?
    public let tool_call_id: String?
    public init(role: String, content: String? = nil, calls: [ToolCall]? = nil, callID: String? = nil) {
        self.role = role; self.content = content; tool_calls = calls; tool_call_id = callID
    }
}

public struct FrameMetadata: Codable, Sendable {
    public let id: String
    public let timestamp: Date?
    public let available: Bool
    public let stale: Bool
    public let timestampBasis: String
    public init(id: String = UUID().uuidString, timestamp: Date? = nil, available: Bool,
                stale: Bool = false, timestampBasis: String = "capture time unknown") {
        self.id = id; self.timestamp = timestamp; self.available = available
        self.stale = stale; self.timestampBasis = timestampBasis
    }
}

public struct Evidence: Codable, Sendable, Equatable {
    public let reference: String
    public let title: String
    public let excerpt: String
    public let url: String?
    public let date: String?
    public init(reference: String, title: String, excerpt: String, url: String? = nil, date: String? = nil) {
        self.reference = reference; self.title = title; self.excerpt = excerpt; self.url = url; self.date = date
    }
    func bounded() -> Evidence {
        Evidence(reference: String(reference.prefix(160)), title: String(title.prefix(200)),
                 excerpt: String(excerpt.prefix(800)), url: url.map { String($0.prefix(1000)) },
                 date: date.map { String($0.prefix(80)) })
    }
}

public struct ToolResult: Codable, Sendable {
    public let status: String
    public let detail: String
    public let evidence: [Evidence]
    public let frame: FrameMetadata?
    public init(status: String = "ok", detail: String, evidence: [Evidence] = [], frame: FrameMetadata? = nil) {
        self.status = status; self.detail = detail; self.evidence = evidence; self.frame = frame
    }
    func bounded() -> ToolResult {
        ToolResult(status: String(status.prefix(80)), detail: String(detail.prefix(1500)),
                   evidence: evidence.prefix(3).map { $0.bounded() }, frame: frame)
    }
}

public struct ExecutionTrace: Codable, Sendable {
    public let tool: String
    public let arguments: String? // Only validated arguments; never model reasoning.
    public let milliseconds: Int
    public let outcome: String
    public let references: [String]
}

public struct UserMood: Codable, Sendable {
    public let label: String
    public let basis: String
    public enum TraceOutcome: String, Codable, Sendable {
        case neutralFallback = "neutral_fallback"
        case modelNotReady = "model_not_ready"
    }
    public var traceOutcome: TraceOutcome? = nil
    public init(label: String, basis: String) {
        self.label = label; self.basis = basis
    }
}

public struct AgentAnswer: Sendable {
    public let text: String
    public let evidence: [Evidence]
    public let trace: [ExecutionTrace]
    public let exhausted: Bool
    public var mood: UserMood? = nil
    public let turnID: UUID
}

public struct AgentLimits: Sendable {
    public var modelCalls = 6
    public var toolCalls = 6
    public var seconds: TimeInterval = 90
    public var operationSeconds: TimeInterval = 25
    public init() {}
}

public struct AgentServices: Sendable {
    public var web: @Sendable (String) async throws -> ToolResult
    public var classifyMood: (@Sendable (String) async -> UserMood)?
    public var vision: @Sendable (String) async throws -> ToolResult
    public init(web: @escaping @Sendable (String) async throws -> ToolResult,
                vision: @escaping @Sendable (String) async throws -> ToolResult,
                classifyMood: (@Sendable (String) async -> UserMood)? = nil) {
        self.web = web; self.vision = vision; self.classifyMood = classifyMood
    }
}

public enum AgentError: Error { case imageRequired, timeout, malformedResponse, unavailable, http(Int), invalidKnowledge }

func jsonText<T: Encodable>(_ value: T) -> String {
    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]; encoder.dateEncodingStrategy = .iso8601
    return String(data: (try? encoder.encode(value)) ?? Data(), encoding: .utf8) ?? "{}"
}

// Operations must cooperate with cancellation (URLSession and Task.sleep do).
func bounded<T: Sendable>(seconds: TimeInterval, operation: @escaping @Sendable () async throws -> T) async throws -> T {
    try Task.checkCancellation()
    return try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            try await Task.sleep(nanoseconds: UInt64(max(0.001, seconds) * 1_000_000_000))
            throw AgentError.timeout
        }
        defer { group.cancelAll() }
        return try await group.next()!
    }
}
