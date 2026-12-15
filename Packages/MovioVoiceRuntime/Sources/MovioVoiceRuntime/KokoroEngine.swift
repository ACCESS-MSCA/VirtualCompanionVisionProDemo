import Foundation
import FluidAudio

public actor KokoroEngine {
    private let manager = KokoroAneManager(version: .v3)
    private var preparation: Task<Void, Error>?
    private var ready = false

    public init() {}

    public var isReady: Bool { ready }

    public func prepare() async throws {
        if ready { return }
        if let preparation { return try await preparation.value }
        let manager = manager
        let task = Task { try await manager.initialize(preloadVoices: ["af_heart", "am_michael"]) }
        preparation = task
        do {
            try await task.value
            ready = true
            preparation = nil
        } catch {
            preparation = nil
            throw error
        }
    }

    public func synthesize(_ text: String, voice: String, speed: Float) async throws -> [Float] {
        try Task.checkCancellation()
        try await prepare()
        try Task.checkCancellation()
        let result = try await manager.synthesizeDetailed(text: text, voice: voice, speed: speed)
        try Task.checkCancellation()
        guard !result.samples.isEmpty, result.samples.allSatisfy(\.isFinite) else {
            throw CocoaError(.coderInvalidValue)
        }
        return result.samples
    }
}
