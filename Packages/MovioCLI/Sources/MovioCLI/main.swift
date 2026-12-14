import Foundation
import Darwin
import ImageIO
import UniformTypeIdentifiers
import MovioAgent
import MovioVoiceRuntime

private enum CLIError: Error { case usage(String) }
private actor DemoModel {
    static let routes: [String: [String]] = [
        "local": ["search_play_knowledge"],
        "vision": ["inspect_current_frame"],
        "local-vision": ["search_play_knowledge", "inspect_current_frame"],
        "web": ["search_play_knowledge", "search_web"]
    ]
    private var calls: [String]
    private var sequence = 0
    private let localOnly: Bool

    init(calls: [String]) {
        self.calls = calls
        localOnly = calls == Self.routes["local"]
    }

    func next() -> AgentMessage {
        guard !calls.isEmpty else {
            let text = localOnly
                ? "Offline harness demonstration completed. Consult the evidence field for local retrieval results; this scripted answer does not measure model quality."
                : "Offline harness demonstration completed. Consult the evidence field for fixture results."
            return AgentMessage(role: "assistant", content: text)
        }
        let name = calls.removeFirst()
        sequence += 1
        let arguments: String
        switch name {
        case "inspect_current_frame": arguments = #"{"question":"What object is on the stage?"}"#
        case "search_web": arguments = #"{"query":"public performance schedule"}"#
        default: arguments = #"{"query":"author","max_results":3}"#
        }
        return AgentMessage(role: "assistant", calls: [ToolCall(id: "fixture-\(sequence)", name: name, arguments: arguments)])
    }
}

@main struct MovioCLI {
    static func main() async {
        signal(SIGINT, SIG_IGN)
        let execution = Task { try await run() }
        let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        interrupt.setEventHandler { execution.cancel() }
        interrupt.resume()
        defer { interrupt.cancel() }
        do { try await execution.value }
        catch is CancellationError { fail("Turn cancelled.", code: 130) }
        catch CLIError.usage(let message) { fail(message) }
        catch { fail("Turn failed. Check the image, knowledge file, credentials and provider availability. No provider body or credentials are logged.") }
    }
    static func fail(_ message: String, code: Int32 = 1) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8)); exit(code)
    }
    static func run() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.contains("--help") || args.isEmpty {
            print("""
            Movio V0.2 — Swift harness → Swift orchestrator → Nemotron
            movio --image screenshot.png --prompt "Who wrote this play?" [--knowledge play.json]
                  [--mood auto|off|neutral|happy|calm|sad|crying|angry|anxious] [--prepare-mood-model] [--demo] [--trace-jsonl path]
                  [--demo-route local|vision|local-vision|web]
            Every turn requires a valid image. Pixels are sent only if Nemotron requests inspection.
            Output: JSON with text, userMood, moodBasis, evidence and execution trace.
            Credentials: MOVIO_NVIDIA_API_KEY, MOVIO_TAVILY_API_KEY (optional).
            Auto mood uses MOVIO_MOOD_MODEL_DIR when supplied; --prepare-mood-model permits initial download.
            Otherwise auto mood abstains to neutral. --demo uses a scripted model and no remote tools.
            """)
            return
        }
        var values: [String: String] = [:]; var flags = Set<String>(); var i = 0
        let switches: Set<String> = ["--demo", "--prepare-mood-model"]
        let options: Set<String> = ["--image", "--prompt", "--knowledge", "--mood", "--trace-jsonl", "--demo-route"]
        while i < args.count {
            let arg = args[i]
            if switches.contains(arg) { flags.insert(arg); i += 1; continue }
            guard options.contains(arg), i + 1 < args.count, values[arg] == nil else {
                throw CLIError.usage("Unknown, duplicate or incomplete option. Use --help.")
            }
            values[arg] = args[i + 1]; i += 2
        }
        guard let path = values["--image"], let prompt = values["--prompt"],
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.count <= 4000 else {
            throw CLIError.usage("Every turn requires --image and a nonempty --prompt (up to 4000 characters).")
        }
        let demo = flags.contains("--demo")
        let fixtureRoute = values["--demo-route"] ?? "local"
        guard let calls = DemoModel.routes[fixtureRoute], demo || values["--demo-route"] == nil else {
            throw CLIError.usage("--demo-route requires --demo and a known fixture route.")
        }
        let moodOption = values["--mood"] ?? "auto"
        let turn = TurnTrace(moodMode: ["auto", "off"].contains(moodOption) ? moodOption : "manual",
                             mode: demo ? "offline" : "live")
        turn.accept()
        let traceURL = values["--trace-jsonl"].map { URL(fileURLWithPath: $0) }
        let output: MovioTurnOutput
        do {
            output = try await execute(path: path, prompt: prompt, values: values, flags: flags,
                                       demo: demo, calls: calls, moodOption: moodOption, turn: turn)
        } catch {
            turn.finish(TurnTrace.failure(error))
            if let traceURL { try turn.snapshot().appendJSONLine(to: traceURL) }
            try Task.checkCancellation()
            throw error
        }
        if let traceURL { try turn.snapshot().appendJSONLine(to: traceURL) }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        print(String(decoding: try encoder.encode(output), as: UTF8.self))
    }

    private static func execute(path: String, prompt: String, values: [String: String], flags: Set<String>,
                                demo: Bool, calls: [String], moodOption: String, turn: TurnTrace) async throws -> MovioTurnOutput {
        try Task.checkCancellation()
        let image = try turn.measure("image", name: "import_and_prepare") { try prepareImage(path: path) }
        try Task.checkCancellation()
        let frame = FrameMetadata(timestamp: Date(), available: true,
            timestampBasis: "CLI import time; original capture time unknown")
        let env = ProcessInfo.processInfo.environment
        let key = env["NVIDIA_API_KEY"] ?? env["MOVIO_NVIDIA_API_KEY"] ?? ""
        let webKey = env["MOVIO_TAVILY_API_KEY"] ?? ""
        guard demo || !key.isEmpty else { throw CLIError.usage("Set MOVIO_NVIDIA_API_KEY in your environment. Use --demo for an offline harness check.") }
        let knowledge = try values["--knowledge"].map { try PlayKnowledge.load(data: Data(contentsOf: URL(fileURLWithPath: $0))) } ?? PlayKnowledge.load()
        let moodTool: (@Sendable (String) async -> UserMood)?
        let fallbackMood: UserMood
        if moodOption == "auto" {
            let classifier = MoodClassifier()
            if !demo, let directory = env["MOVIO_MOOD_MODEL_DIR"] {
                try await turn.measure("model_preparation", name: "goemotions") {
                    try await classifier.prepare(directory: URL(fileURLWithPath: directory))
                }
            } else if !demo, flags.contains("--prepare-mood-model") {
                try await turn.measure("model_preparation", name: "goemotions") { try await classifier.prepare() }
            }
            moodTool = { text in
                let decision = await classifier.classify(text)
                var mood = UserMood(label: decision.mood.rawValue, basis: decision.reason)
                mood.traceOutcome = decision.modelNotReady ? .modelNotReady : (decision.scores.isEmpty ? .neutralFallback : nil)
                return mood
            }
            fallbackMood = UserMood(label: "neutral", basis: "No local mood estimate")
        } else {
            moodTool = nil
            if moodOption == "off" {
                fallbackMood = UserMood(label: "neutral", basis: "Automatic mood estimation is off")
            } else {
                guard let manual = TurnMood(rawValue: moodOption) else { throw CLIError.usage("Unknown mood. Use --help.") }
                fallbackMood = UserMood(label: manual.rawValue, basis: "Manual delivery preference")
            }
        }
        let script = DemoModel(calls: calls)
        let orchestrator = MovioOrchestrator(model: { messages in
            if demo { return await script.next() }
            return try await NvidiaAgentClient().send(messages: messages, apiKey: key, includeMood: moodTool != nil)
        })
        let services = AgentServices(web: { query in
            if demo { return ToolResult(detail: "Synthetic web result; no public facts verified.") }
            return try await TavilySearchClient().search(query: query, apiKey: webKey)
        }, vision: { question in
            if demo {
                return ToolResult(detail: "Synthetic frame observation.", evidence: [
                    Evidence(reference: "frame:fixture", title: "Synthetic frame", excerpt: "A blue square is visible.")
                ])
            }
            return try await FrameVisionClient().inspect(image: image, question: question, frame: frame, apiKey: key)
        }, classifyMood: moodTool)
        let harness = AgentHarness(knowledge: knowledge, orchestrator: orchestrator, services: services,
            sensitiveValues: [key, webKey])
        let answer = try await harness.run(request: prompt, frame: frame, turn: turn)
        let mood = answer.mood ?? fallbackMood
        return MovioTurnOutput(answer: answer, userMood: mood.label, moodBasis: mood.basis)
    }

    private static func prepareImage(path: String) throws -> Data {
        let imageURL = URL(fileURLWithPath: path)
        let attributes = try FileManager.default.attributesOfItem(atPath: imageURL.path)
        guard let size = attributes[.size] as? NSNumber, size.intValue > 0, size.intValue <= 20_000_000 else {
            throw CLIError.usage("Image must be between 1 byte and 20 MB.")
        }
        let raw = try Data(contentsOf: imageURL)
        guard let source = CGImageSourceCreateWithData(raw as CFData, nil),
              let thumbnail = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: 1280,
                kCGImageSourceCreateThumbnailWithTransform: true] as CFDictionary) else {
            throw CLIError.usage("--image must name a decodable image file.")
        }
        let encoded = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(encoded, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw CLIError.usage("Could not prepare image.")
        }
        CGImageDestinationAddImage(destination, thumbnail, [kCGImageDestinationLossyCompressionQuality: 0.7] as CFDictionary)
        guard CGImageDestinationFinalize(destination), encoded.length <= 3_000_000 else {
            throw CLIError.usage("Prepared screenshot exceeds 3 MB; choose a smaller image.")
        }
        return encoded as Data // Frozen once; never re-read a model-supplied path.
    }
}
