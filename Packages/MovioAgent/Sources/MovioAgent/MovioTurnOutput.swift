import Foundation

/// Application output: mood is a tentative local estimate or a manual delivery preference.
public struct MovioTurnOutput: Codable, Sendable {
    public let turnID: UUID?
    public let text: String
    public let userMood: String
    public let moodBasis: String
    public let evidence: [Evidence]
    public let trace: [ExecutionTrace]
    public let exhausted: Bool
    public init(answer: AgentAnswer, userMood: String, moodBasis: String) {
        turnID = answer.turnID
        text = answer.text; self.userMood = userMood; self.moodBasis = moodBasis
        evidence = answer.evidence; trace = answer.trace; exhausted = answer.exhausted
    }
}
