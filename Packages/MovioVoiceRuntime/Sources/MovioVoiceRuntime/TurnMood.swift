import Foundation

public enum TurnMood: String, CaseIterable, Identifiable, Sendable {
    case neutral, happy, calm, sad, crying, angry, anxious
    public var id: String { rawValue }

    public var responseInstruction: String {
        switch self {
        case .neutral, .calm: return "Use a friendly, neutral, concise tone. Do not assume an emotional state."
        case .happy: return "Use light warmth and enthusiasm when appropriate."
        case .sad, .crying: return "Use gentle, supportive wording without exaggerated sympathy."
        case .angry: return "Keep the response calm, practical, and respectful. Do not mirror anger."
        case .anxious: return "Use clear, measured wording and a practical next step when useful."
        }
    }

    /// These are response delivery presets, not emotion-detection rules.
    public var prosody: SpeechProsody {
        switch self {
        case .neutral, .calm: return .init(speed: 1.0, pitchCents: 0)
        case .happy: return .init(speed: 1.04, pitchCents: 35)
        case .sad, .crying: return .init(speed: 0.94, pitchCents: -25)
        case .angry: return .init(speed: 0.97, pitchCents: 0)
        case .anxious: return .init(speed: 0.95, pitchCents: -10)
        }
    }
}

public struct SpeechProsody: Sendable {
    public let speed: Float
    public let pitchCents: Float
}

public struct MoodDecision: Sendable {
    public let mood: TurnMood
    public let scores: [String: Double]
    public let reason: String
    public let elapsedMs: Int
    public var modelNotReady = false

    public static func neutral(_ reason: String, modelNotReady: Bool = false) -> MoodDecision {
        .init(mood: .neutral, scores: [:], reason: reason, elapsedMs: 0, modelNotReady: modelNotReady)
    }

    // GoEmotions has no "crying" state; never infer that behavior from text.
    // Fixed label mapping and abstention thresholds interpret model outputs only.
    public static func resolve(scores: [String: Double], elapsedMs: Int = 0) -> MoodDecision {
        let groups: [(TurnMood, [String])] = [
            (.happy, ["joy", "amusement", "excitement", "gratitude", "optimism", "love"]),
            (.sad, ["sadness", "grief", "disappointment", "remorse"]),
            (.angry, ["anger", "annoyance", "disgust"]),
            (.anxious, ["fear", "nervousness"])
        ]
        let ranked = groups.map { mood, labels in
            (mood, labels.compactMap { scores[$0] }.max() ?? 0)
        }.sorted { $0.1 > $1.1 }
        let top = ranked[0]
        let neutralScore = scores["neutral"] ?? 0
        let reason: String
        let selected: TurnMood
        if !scores.values.allSatisfy({ $0.isFinite && (0...1).contains($0) }) {
            selected = .neutral; reason = "Invalid model scores"
        } else if top.1 < 0.65 || neutralScore >= top.1 {
            selected = .neutral; reason = "Neutral or uncertain model evidence"
        } else if ranked[1].1 >= 0.40 && top.1 - ranked[1].1 < 0.20 {
            selected = .neutral; reason = "Mixed model evidence"
        } else {
            selected = top.0; reason = "Tentative current-turn model estimate"
        }
        return .init(mood: selected, scores: scores, reason: reason, elapsedMs: elapsedMs)
    }
}
