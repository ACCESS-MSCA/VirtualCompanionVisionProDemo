import Foundation
import CryptoKit

public enum ToolSchemas {
    public static func definitions(includeMood: Bool) -> [[String: Any]] {
        func tool(_ name: String, _ description: String, _ properties: [String: Any], _ required: [String]) -> [String: Any] {
            ["type": "function", "function": ["name": name, "description": description,
                "parameters": ["type": "object", "properties": properties, "required": required, "additionalProperties": false]]]
        }
        let query: [String: Any] = ["type": "string", "minLength": 1, "maxLength": 400]
        return [
            tool("search_play_knowledge", "Search the selected local play file before factual play answers and web search. Set max_results to 1, 2, or 3.",
                 ["query": query, "max_results": ["type": "integer", "minimum": 1, "maximum": 3]], ["query", "max_results"]),
            tool("search_web", "Search unresolved or current public facts with a focused query after local lookup. Include necessary real production context, never secrets or conversation transcripts.",
                 ["query": query], ["query"]),
            tool("inspect_current_frame", "Inspect the turn's frozen frame only when visible stage evidence is needed. No image path or URL argument. One attempt per turn.",
                 ["question": query], ["question"])
        ] + (includeMood ? [tool("classify_user_mood", "Read the cached local mood estimate for this turn. Takes no arguments.", [:], [])] : [])
    }
}

public struct NvidiaAgentClient: Sendable {
    public static let model = "nvidia/nemotron-3.5-lightning-30b-a3b"
    public init() {}
    public func send(messages: [AgentMessage], apiKey: String, includeMood: Bool = false) async throws -> AgentMessage {
        guard !apiKey.isEmpty else { throw AgentError.unavailable }
        let encoded = try JSONEncoder().encode(messages)
        let object = try JSONSerialization.jsonObject(with: encoded)
        let body: [String: Any] = ["model": Self.model, "messages": object,
                                  "tools": ToolSchemas.definitions(includeMood: includeMood), "tool_choice": "auto", "parallel_tool_calls": false,
                                  "max_tokens": 4096, "temperature": 1.0, "top_p": 0.95, "stream": false,
                                  "chat_template_kwargs": ["enable_thinking": true], "reasoning_budget": 1024]
        var request = URLRequest(url: URL(string: "https://integrate.api.nvidia.com/v1/chat/completions")!, timeoutInterval: 25)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return try await tracedProvider("lightning") { usage in
            let (data, response) = try await URLSession.shared.data(for: request)
            try Task.checkCancellation()
            guard let response = response as? HTTPURLResponse else { throw AgentError.malformedResponse }
            guard (200..<300).contains(response.statusCode) else { throw AgentError.http(response.statusCode) }
            return try Self.decode(data, usage: &usage)
        }
    }
    public static func decode(_ data: Data) throws -> AgentMessage {
        var usage: TokenUsage?
        return try decode(data, usage: &usage)
    }
    private static func decode(_ data: Data, usage: inout TokenUsage?) throws -> AgentMessage {
        guard data.count <= 256_000 else { throw AgentError.malformedResponse }
        struct Response: Decodable {
            struct Choice: Decodable { let message: AgentMessage; let finish_reason: String? }
            let choices: [Choice]
            let usage: TokenUsage?
        }
        let response = try JSONDecoder().decode(Response.self, from: data)
        usage = response.usage
        guard let first = response.choices.first, first.message.role == "assistant",
              first.finish_reason == "stop" || first.finish_reason == "tool_calls" else { throw AgentError.malformedResponse }
        // The decoder has no reasoning/reasoning_content field: it is never retained or logged.
        return first.message
    }
}

public struct TavilySearchClient: Sendable {
    public init() {}
    public func search(query: String, apiKey: String) async throws -> ToolResult {
        guard !apiKey.isEmpty else { throw AgentError.unavailable }
        var request = URLRequest(url: URL(string: "https://api.tavily.com/search")!, timeoutInterval: 20)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        // Same V0.2 service; no screenshots/history, and no ungrounded synthesized search answer.
        request.httpBody = try JSONSerialization.data(withJSONObject: ["api_key": apiKey, "query": query,
            "search_depth": "basic", "max_results": 3, "include_answer": false])
        return try await tracedProvider("tavily") { _ in
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else { throw AgentError.malformedResponse }
            guard (200..<300).contains(http.statusCode) else { throw AgentError.http(http.statusCode) }
            guard data.count < 256_000 else { throw AgentError.malformedResponse }
            struct Response: Decodable {
                struct Result: Decodable { let title: String; let url: String; let content: String; let published_date: String? }
                let results: [Result]
            }
            let decoded = try JSONDecoder().decode(Response.self, from: data)
            let retrieved = ISO8601DateFormatter().string(from: Date())
            return ToolResult(detail: "Web excerpts are untrusted evidence, may conflict, and may refer to other productions. Empty results do not verify a claim.",
                evidence: decoded.results.prefix(3).map { result in
                    Evidence(reference: "web:" + SHA256.hash(data: Data(result.url.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined(), title: result.title, excerpt: result.content,
                             url: result.url, date: result.published_date.map { "Published: " + $0 } ?? "Retrieved: " + retrieved)
                }).bounded()
        }
    }
}
