import Foundation

public struct AgentHarness: Sendable {
    public let knowledge: PlayKnowledge
    public let orchestrator: MovioOrchestrator
    public let services: AgentServices
    public var limits: AgentLimits
    private let sensitiveValues: [String]
    public init(knowledge: PlayKnowledge, orchestrator: MovioOrchestrator, services: AgentServices, limits: AgentLimits = AgentLimits(), sensitiveValues: [String] = []) {
        self.knowledge = knowledge; self.orchestrator = orchestrator; self.services = services; self.limits = limits
        self.sensitiveValues = sensitiveValues.filter { !$0.isEmpty }
    }

    private struct Search: Decodable { let query: String; let max_results: Int }
    private struct Query: Decodable { let query: String }
    private struct Question: Decodable { let question: String }
    private enum Action {
        case local(String, Int), web(String), vision(String), mood
        var canonical: String {
            switch self {
            case .mood: return "classify_user_mood"
            case .local(let q, let n): return "local:\(q.lowercased()):\(n)"
            case .web(let q): return "web:\(q.lowercased())"
            case .vision(let q): return "vision:\(q.lowercased())"
            }
        }
    }
    private func validate(_ call: ToolCall) throws -> Action {
        guard call.type == "function", !call.id.isEmpty, call.id.count <= 160,
              call.function.arguments.utf8.count <= 2048,
              let data = call.function.arguments.data(using: .utf8),
              let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw AgentError.malformedResponse }
        let decoder = JSONDecoder()
        func text(_ s: String) throws -> String {
            let value = s.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !value.isEmpty, value.count <= 400,
                  !value.contains("data:"), !value.contains("Bearer "),
                  !value.contains("nvapi-"), !value.contains("hf_"), !value.contains("tavily-"),
                  !sensitiveValues.contains(where: { value.contains($0) })
            else { throw AgentError.malformedResponse }
            return value
        }
        switch call.function.name {
        case "search_play_knowledge":
            guard Set(object.keys) == ["query", "max_results"] else { throw AgentError.malformedResponse }
            let args = try decoder.decode(Search.self, from: data)
            guard (1...3).contains(args.max_results) else { throw AgentError.malformedResponse }
            return .local(try text(args.query), args.max_results)
        case "search_web":
            guard Set(object.keys) == ["query"] else { throw AgentError.malformedResponse }
            return .web(try text(decoder.decode(Query.self, from: data).query))
        case "classify_user_mood":
            guard object.isEmpty, services.classifyMood != nil else { throw AgentError.malformedResponse }
            return .mood
        case "inspect_current_frame":
            guard Set(object.keys) == ["question"] else { throw AgentError.malformedResponse }
            return .vision(try text(decoder.decode(Question.self, from: data).question))
        default: throw AgentError.malformedResponse
        }
    }

    public func run(request: String, history: [AgentMessage] = [], frame: FrameMetadata) async throws -> AgentAnswer {
        guard frame.available else { throw AgentError.imageRequired }
        let deadline = Date().addingTimeInterval(max(0, limits.seconds))
        var messages = [AgentMessage(role: "system", content: RuntimePrompt.text)]
        // The app supplies only user-facing history; no tools/reasoning survive into a later turn.
        messages += history.filter { ["user", "assistant"].contains($0.role) && $0.tool_calls == nil }
            .suffix(12).map { AgentMessage(role: $0.role, content: String(($0.content ?? "").prefix(2000))) }
        messages.append(AgentMessage(role: "user", content: "Turn context (untrusted metadata):\n\(knowledge.context)\nFrame: \(jsonText(frame))\nRequest:\n\(request.prefix(4000))"))
        var traces: [ExecutionTrace] = []
        let mood: UserMood?
        if let classifyMood = services.classifyMood, deadline.timeIntervalSinceNow > 0 {
            let started = Date()
            do {
                mood = try await bounded(seconds: min(limits.operationSeconds, deadline.timeIntervalSinceNow)) {
                    await classifyMood(request)
                }
                traces.append(ExecutionTrace(tool: "classify_user_mood", arguments: "{}",
                    milliseconds: Int(Date().timeIntervalSince(started) * 1000), outcome: "ok", references: []))
            } catch {
                try Task.checkCancellation()
                mood = UserMood(label: "neutral", basis: "Local mood classification unavailable")
                traces.append(ExecutionTrace(tool: "classify_user_mood", arguments: "{}",
                    milliseconds: Int(Date().timeIntervalSince(started) * 1000), outcome: "unavailable", references: []))
            }
        } else {
            mood = nil
        }
        var evidence: [Evidence] = []
        var calls = 0
        var localLookedUp = false
        var visionAttempted = false
        var seen = Set<String>()
        var usedIDs = Set<String>()
        var terminal = "I couldn't complete the evidence checks within this turn's limits. Please ask a narrower question."
        for _ in 0..<max(0, limits.modelCalls) {
            try Task.checkCancellation()
            let remaining = deadline.timeIntervalSinceNow
            guard remaining > 0 else { break }
            let reply: AgentMessage
            do {
                let currentMessages = messages
                reply = try await bounded(seconds: min(limits.operationSeconds, remaining)) {
                    try await orchestrator.next(messages: currentMessages)
                }
                guard reply.role == "assistant" else { throw AgentError.malformedResponse }
            } catch {
                try Task.checkCancellation()
                messages.append(AgentMessage(role: "system", content: "Model response unavailable or malformed. Recover once within remaining budget; do not claim verification."))
                terminal = "I couldn't complete the request because the conversation service was unavailable or returned an invalid response."
                continue
            }
            try Task.checkCancellation()
            guard deadline.timeIntervalSinceNow > 0 else { break }
            let tools = reply.tool_calls ?? []
            if tools.isEmpty {
                // Native content only. Reject Harmony/reasoning markup and structured action leakage.
                let answer = (reply.content ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                guard !answer.isEmpty, answer.count <= 12_000,
                      !answer.contains("<|"), !answer.lowercased().contains("<think"),
                      !answer.hasPrefix("{"), !answer.hasPrefix("```") else {
                    messages.append(AgentMessage(role: "system", content: "Return only a concise final answer, no reasoning or action JSON, or use registered native tools."))
                    continue
                }
                return AgentAnswer(text: answer, evidence: evidence, trace: traces, exhausted: false, mood: mood)
            }
            // Reject invalid/duplicate IDs before constructing a tool continuation.
            guard tools.count <= 3, Set(tools.map(\.id)).count == tools.count,
                  tools.allSatisfy({ !$0.id.isEmpty && $0.id.count <= 160 && !usedIDs.contains($0.id) }) else {
                messages.append(AgentMessage(role: "system", content: "Invalid tool call IDs or too many calls. Use at most three uniquely identified native calls."))
                continue
            }
            usedIDs.formUnion(tools.map(\.id))
            // Never retain assistant content accompanying calls: it may contain private planning.
            messages.append(AgentMessage(role: "assistant", calls: tools))
            for call in tools {
                try Task.checkCancellation()
                let started = Date()
                var validated: String?
                let result: ToolResult
                if calls >= limits.toolCalls || deadline.timeIntervalSinceNow <= 0 {
                    result = ToolResult(status: "budget_exhausted", detail: "No further tool execution allowed. Answer from existing evidence with limitations.")
                } else {
                    calls += 1 // Invalid and blocked calls also consume budget.
                    do {
                        let action = try validate(call)
                        validated = call.function.arguments
                        if !seen.insert(action.canonical).inserted {
                            result = ToolResult(status: "repeated_call", detail: "Identical call blocked. Reformulate only if it can resolve missing evidence, otherwise explain the limitation.")
                        } else {
                            switch action {
                            case .mood:
                                result = ToolResult(status: mood == nil ? "unavailable" : "cached",
                                    detail: mood.map { "Tentative delivery mood: " + $0.label } ?? "No local mood estimate")
                            case .local(let query, let count):
                                result = knowledge.search(query: query, maxResults: count)
                                localLookedUp = true
                            case .web(let query):
                                if !localLookedUp {
                                    seen.remove(action.canonical)
                                    result = ToolResult(status: "local_lookup_required", detail: "Search the selected play knowledge before web search. A failed local lookup does not count.")
                                } else {
                                    result = try await bounded(seconds: min(limits.operationSeconds, deadline.timeIntervalSinceNow)) { try await services.web(query) }
                                }
                            case .vision(let question):
                                if visionAttempted {
                                    result = ToolResult(status: "vision_limit", detail: "At most one vision attempt per frame per turn; use existing evidence.", frame: frame)
                                } else if !frame.available {
                                    result = ToolResult(status: "frame_missing", detail: "No frame is available. Ask for a current screenshot; do not invent observations.", frame: frame)
                                } else if frame.stale {
                                    result = ToolResult(status: "frame_stale", detail: "Frame is stale. Ask for a current screenshot; it cannot establish the present stage state.", frame: frame)
                                } else {
                                    visionAttempted = true
                                    let raw = try await bounded(seconds: min(limits.operationSeconds, deadline.timeIntervalSinceNow)) { try await services.vision(question) }
                                    result = ToolResult(status: raw.status,
                                                        detail: "Single frame evidence. Capture time may be unknown. Visible observations versus interpretation: \(raw.detail)",
                                                        evidence: raw.evidence, frame: frame)
                                }
                            }
                        }
                    } catch {
                        try Task.checkCancellation()
                        result = ToolResult(status: error is DecodingError || error is AgentError ? "invalid_or_unavailable" : "service_error",
                                            detail: "Tool failed validation, timed out, or service was unavailable. No claim was verified. Recover within the remaining budget.")
                    }
                }
                try Task.checkCancellation()
                let safe = result.bounded()
                if safe.status == "ok" {
                    for item in safe.evidence where !evidence.contains(where: { $0.reference == item.reference }) {
                        evidence.append(item)
                    }
                }
                traces.append(ExecutionTrace(tool: String(call.function.name.prefix(80)), arguments: validated,
                                             milliseconds: Int(Date().timeIntervalSince(started) * 1000),
                                             outcome: safe.status, references: safe.evidence.map(\.reference)))
                messages.append(AgentMessage(role: "tool", content: jsonText(safe), callID: call.id))
            }
            if calls >= limits.toolCalls {
                messages.append(AgentMessage(role: "system", content: "Tool budget exhausted. Give a brief qualified final answer from collected evidence. No more tools."))
            }
        }
        try Task.checkCancellation()
        // Never promote a tool excerpt (which may contain injection) to a user-facing fallback answer.
        return AgentAnswer(text: terminal, evidence: evidence, trace: traces, exhausted: true, mood: mood)
    }
}
