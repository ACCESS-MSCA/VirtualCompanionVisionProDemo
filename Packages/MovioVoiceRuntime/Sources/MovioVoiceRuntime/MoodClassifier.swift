import Foundation
import CoreML
import NaturalLanguage

/// The transcript stays on this device. Only initial model acquisition uses the network.
public actor MoodClassifier {
    private var model: MLModel?
    private var tokenizer: RobertaTokenizer?
    private var labels: [String] = []

    public init() {}

    public func prepare(directory: URL? = nil,
                        progress: @Sendable (String) async -> Void = { _ in }) async throws {
        if model != nil { return }
        let root: URL
        if let directory { root = directory }
        else { root = try await MoodModelAssets.download(progress: progress) }
        await progress("Compiling mood model on this device…")
        let compiled = root.appendingPathComponent("GoEmotions.mlmodelc", isDirectory: true)
        if !FileManager.default.fileExists(atPath: compiled.path) {
            let temporary = try await MLModel.compileModel(at: root.appendingPathComponent("model.mlpackage"))
            try FileManager.default.moveItem(at: temporary, to: compiled)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        let loaded = try MLModel(contentsOf: compiled, configuration: configuration)
        guard loaded.modelDescription.inputDescriptionsByName["input_ids"]?.multiArrayConstraint?.shape == [1, 128],
              loaded.modelDescription.inputDescriptionsByName["attention_mask"] != nil,
              loaded.modelDescription.outputDescriptionsByName["output"]?.multiArrayConstraint?.shape == [1, 28] else {
            throw CocoaError(.coderInvalidValue)
        }
        let config = try JSONDecoder().decode(LabelConfig.self, from: Data(contentsOf: root.appendingPathComponent("config.json")))
        let names = (0..<28).compactMap { config.id2label[String($0)] }
        guard names.count == 28, names.contains("neutral") else { throw CocoaError(.coderInvalidValue) }
        let tokens = try RobertaTokenizer(directory: root)
        labels = names
        tokenizer = tokens
        model = loaded
        await progress("Mood model ready — inference stays on device")
    }

    public func classify(_ text: String) -> MoodDecision {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !Task.isCancelled else { return .neutral("Cancelled") }
        guard !trimmed.isEmpty else { return .neutral("No transcript") }
        guard trimmed.count <= 8192 else { return .neutral("Transcript exceeds classifier context") }
        let language = NLLanguageRecognizer()
        language.processString(trimmed)
        guard language.dominantLanguage == .english else { return .neutral("Classifier supports English only") }
        guard let model, let tokenizer else { return .neutral("Mood model not ready; using neutral", modelNotReady: true) }
        let started = ProcessInfo.processInfo.systemUptime
        do {
            let encoding = try tokenizer.encode(trimmed)
            guard !encoding.truncated else { return .neutral("Transcript exceeds 128-token model context") }
            let ids = try MLMultiArray(shape: [1, 128], dataType: .int32)
            let mask = try MLMultiArray(shape: [1, 128], dataType: .int32)
            for i in 0..<128 {
                ids[i] = NSNumber(value: encoding.ids[i]); mask[i] = NSNumber(value: encoding.mask[i])
            }
            let input = try MLDictionaryFeatureProvider(dictionary: ["input_ids": ids, "attention_mask": mask])
            // Synchronous prediction keeps access to this MLModel serialized by the actor.
            let prediction = try model.prediction(from: input)
            guard !Task.isCancelled else { return .neutral("Cancelled") }
            guard let logits = prediction.featureValue(for: "output")?.multiArrayValue, logits.count == 28 else {
                return .neutral("Unexpected mood model output")
            }
            var scores: [String: Double] = [:]
            for (index, label) in labels.enumerated() {
                let value = logits[index].doubleValue
                // Multi-label classifier: independent sigmoid, never softmax.
                scores[label] = value >= 0 ? 1 / (1 + exp(-value)) : exp(value) / (1 + exp(value))
            }
            return .resolve(scores: scores, elapsedMs: Int((ProcessInfo.processInfo.systemUptime - started) * 1000))
        } catch {
            return .neutral("Mood inference unavailable: \(error.localizedDescription)")
        }
    }

    private struct LabelConfig: Decodable { let id2label: [String: String] }
}
