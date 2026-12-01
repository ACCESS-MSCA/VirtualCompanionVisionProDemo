import Foundation

public struct PlayKnowledge: Codable, Sendable {
    public struct Section: Codable, Sendable {
        public let id: String
        public let text: String
        public let act: String?
        public let scene: String?
        public let character: String?
        public let source: String?
        public let spoiler: Bool?
    }
    public let playID: String
    public let productionID: String
    public let title: String
    public let production: String
    public let contentVersion: String
    public let sample: Bool
    public let coverage: String
    public let sections: [Section]
    public static func load(data: Data? = nil) throws -> PlayKnowledge {
        let bytes = try data ?? Data(contentsOf: Bundle.module.url(forResource: "play", withExtension: "json")!)
        guard bytes.count <= 1_000_000 else { throw AgentError.invalidKnowledge }
        let value = try JSONDecoder().decode(Self.self, from: bytes)
        guard !value.playID.isEmpty, value.playID.count <= 80,
              !value.productionID.isEmpty, value.productionID.count <= 80, value.sections.count <= 1000,
              Set(value.sections.map(\.id)).count == value.sections.count,
              value.sections.allSatisfy({ !$0.id.isEmpty && $0.id.count <= 60 && $0.text.count <= 20_000 }),
              [value.title,value.production,value.coverage,value.playID,value.productionID,value.contentVersion].allSatisfy({ $0.count <= 1000 })
        else { throw AgentError.invalidKnowledge }
        return value
    }
    public var context: String {
        jsonText(["playID": playID, "productionID": productionID, "title": title,
                  "production": production, "contentVersion": contentVersion, "sample": String(sample)])
    }
    public func search(query: String, maxResults: Int) -> ToolResult {
        let tokens = Set(query.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init))
        var ranked: [(Section, Int, Int)] = []
        for (index, section) in sections.enumerated() {
            let searchable = (section.text + " " + (section.character ?? "") + " " + section.id).lowercased()
            let matches = tokens.filter { searchable.contains($0) }.count
            if matches > 0 { ranked.append((section, matches, index)) }
        }
        ranked.sort { left, right in
            left.1 == right.1 ? left.2 < right.2 : left.1 > right.1
        }
        return ToolResult(detail: "Partial coverage: \(coverage). Sample: \(sample). Empty matches do not prove absence from the file. Production context: \(context)",
                          evidence: ranked.prefix(maxResults).map { section, _, _ in
            Evidence(reference: "local:\(productionID):\(section.id)", title: title + " / " + section.id,
                     excerpt: excerpt(section.text, tokens: tokens), url: section.source, date: contentVersion)
        }).bounded()
    }
    private func excerpt(_ text: String, tokens: Set<String>) -> String {
        let matches = tokens.compactMap { text.range(of: $0, options: .caseInsensitive)?.lowerBound }
        let start = matches.min().map { text.index($0, offsetBy: -120, limitedBy: text.startIndex) ?? text.startIndex } ?? text.startIndex
        let end = text.index(start, offsetBy: 780, limitedBy: text.endIndex) ?? text.endIndex
        return (start > text.startIndex ? "…" : "") + String(text[start..<end]) + (end < text.endIndex ? "…" : "")
    }

}

public enum RuntimePrompt {
    public static var text: String {
        // Missing resources are a packaging error, not a reason to silently weaken agent policy.
        try! String(contentsOf: Bundle.module.url(forResource: "movio-system-v0.3", withExtension: "txt")!, encoding: .utf8)
    }
}
