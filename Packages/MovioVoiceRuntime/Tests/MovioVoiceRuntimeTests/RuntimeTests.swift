import XCTest
@testable import MovioVoiceRuntime

final class RuntimeTests: XCTestCase {
    func testAbstentionAndResponseMapping() {
        XCTAssertEqual(MoodDecision.resolve(scores: ["neutral": 0.9, "sadness": 0.1]).mood, .neutral)
        XCTAssertEqual(MoodDecision.resolve(scores: ["joy": 0.7, "fear": 0.65]).mood, .neutral)
        XCTAssertEqual(MoodDecision.resolve(scores: ["sadness": 0.3]).mood, .neutral)
        XCTAssertEqual(MoodDecision.resolve(scores: ["joy": 0.9]).mood, .happy)
        XCTAssertEqual(MoodDecision.resolve(scores: ["fear": 0.9]).mood, .anxious)
        XCTAssertEqual(MoodDecision.resolve(scores: ["grief": 0.9]).mood, .sad)
        XCTAssertEqual(MoodDecision.resolve(scores: ["joy": .nan]).mood, .neutral)
        for mood in TurnMood.allCases {
            XCTAssertTrue((0.9...1.1).contains(mood.prosody.speed))
            XCTAssertTrue((-50...50).contains(mood.prosody.pitchCents))
        }
    }

    func testTokenizerAgainstReference() throws {
        let directory = try modelDirectory()
        let tokenizer = try RobertaTokenizer(directory: directory)
        let url = Bundle.module.url(forResource: "tokenizer", withExtension: "json", subdirectory: "Fixtures")!
        struct Fixture: Decodable { let text: String; let ids: [Int32]; let mask: [Int32] }
        let fixtures = try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
        for fixture in fixtures {
            let result = try tokenizer.encode(fixture.text)
            XCTAssertEqual(result.ids, fixture.ids, fixture.text)
            XCTAssertEqual(result.mask, fixture.mask, fixture.text)
        }
        XCTAssertTrue(try tokenizer.encode(String(repeating: "long ", count: 160)).truncated)
    }

    func testRealMoodModelAndTurnIsolation() async throws {
        let classifier = MoodClassifier()
        try await classifier.prepare(directory: modelDirectory())
        let cases = [
            ("Who directed Arrival?", TurnMood.neutral),
            ("Fine.", .neutral),
            ("Great, another error.", .neutral),
            ("The character says, 'I am terrified.' Who plays her?", .neutral),
            ("That scene was heartbreaking. When was it filmed?", .neutral),
            ("I am very anxious and scared about tomorrow.", .anxious),
            ("I am so happy and excited!", .happy),
            ("I am excited but also worried about tomorrow.", .neutral),
            ("I am angry, but please give me a neutral answer.", .neutral),
            ("", .neutral),
            ("Καλημέρα, τι κάνεις;", .neutral)
        ]
        var evaluation: [[String: Any]] = []
        for (text, expected) in cases {
            let result = await classifier.classify(text)
            XCTAssertTrue(result.scores.values.allSatisfy { $0.isFinite && (0...1).contains($0) })
            if !result.scores.isEmpty { XCTAssertEqual(result.scores.count, 28) }
            if ["Who directed Arrival?", "I am very anxious and scared about tomorrow.", "I am so happy and excited!"].contains(text) {
                XCTAssertEqual(result.mood, expected)
            }
            evaluation.append(["text": text, "expectedStyleMood": expected.rawValue,
                "actualMood": result.mood.rawValue, "reason": result.reason,
                "elapsedMs": result.elapsedMs, "scores": result.scores])
        }
        // No inferred state from any preceding prompt can carry into empty input.
        let empty = await classifier.classify("")
        XCTAssertEqual(empty.mood, .neutral)
        XCTAssertTrue(empty.scores.isEmpty)
        if let path = ProcessInfo.processInfo.environment["MOVIO_EVALUATION_OUTPUT"] {
            try JSONSerialization.data(withJSONObject: evaluation, options: [.prettyPrinted, .sortedKeys])
                .write(to: URL(fileURLWithPath: path))
        }
    }

    func testRealKokoroProducesAudio() async throws {
        guard ProcessInfo.processInfo.environment["MOVIO_RUN_KOKORO"] == "1" else {
            throw XCTSkip("Set MOVIO_RUN_KOKORO=1 to download and run Kokoro")
        }
        let engine = KokoroEngine()
        try await engine.prepare()
        for (mood, voice) in [(TurnMood.neutral, "af_heart"), (.anxious, "am_michael")] {
            let samples = try await engine.synthesize("Hello, I am Movio. Let us take this one step at a time.",
                                                      voice: voice, speed: mood.prosody.speed)
            XCTAssertGreaterThan(samples.count, 24_000)
            XCTAssertTrue(samples.allSatisfy(\.isFinite))
            XCTAssertGreaterThan(samples.map { abs($0) }.max() ?? 0, 0.001)
        }
        let task = Task { try await engine.synthesize("This obsolete turn must never play.", voice: "af_heart", speed: 1) }
        try await Task.sleep(for: .milliseconds(10))
        task.cancel()
        do { _ = try await task.value; XCTFail("Cancelled synthesis returned playable audio") }
        catch is CancellationError { }
    }

    private func modelDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["MOVIO_MOOD_MODEL_DIR"] else {
            throw XCTSkip("Set MOVIO_MOOD_MODEL_DIR after running Scripts/download_mood_model.py")
        }
        return URL(fileURLWithPath: path)
    }
}
