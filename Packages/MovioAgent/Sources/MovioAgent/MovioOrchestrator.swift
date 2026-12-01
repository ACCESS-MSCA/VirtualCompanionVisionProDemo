import Foundation

/// Swift orchestration is owned by the outer AgentHarness; the remote model only proposes calls.
public struct MovioOrchestrator: Sendable {
    private let model: @Sendable ([AgentMessage]) async throws -> AgentMessage
    public init(model: @escaping @Sendable ([AgentMessage]) async throws -> AgentMessage) {
        self.model = model
    }
    public func next(messages: [AgentMessage]) async throws -> AgentMessage {
        try await model(messages)
    }
}
