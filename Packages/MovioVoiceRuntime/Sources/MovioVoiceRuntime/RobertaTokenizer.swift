import Foundation

/// Byte-level BPE used by the pinned RoBERTa checkpoint. No network or language rules.
public struct RobertaTokenizer: Sendable {
    public struct Encoding: Sendable {
        public let ids: [Int32]
        public let mask: [Int32]
        public let truncated: Bool
    }
    private let vocabulary: [String: Int32]
    private let ranks: [String: Int]
    private let byteCharacters: [UInt8: String]

    public init(directory: URL) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("vocab.json"))
        vocabulary = try JSONDecoder().decode([String: Int32].self, from: data)
        let merges = try String(contentsOf: directory.appendingPathComponent("merges.txt"), encoding: .utf8)
        ranks = Dictionary(uniqueKeysWithValues: merges.split(separator: "\n")
            .filter { !$0.hasPrefix("#") }.enumerated().map { (String($0.element), $0.offset) })
        var bytes = Array(33...126) + Array(161...172) + Array(174...255)
        var scalars = bytes
        var extra = 0
        for byte in 0...255 where !bytes.contains(byte) {
            bytes.append(byte); scalars.append(256 + extra); extra += 1
        }
        byteCharacters = Dictionary(uniqueKeysWithValues: zip(bytes, scalars).map {
            (UInt8($0), String(UnicodeScalar($1)!))
        })
    }

    public func encode(_ text: String, length: Int = 128) throws -> Encoding {
        precondition(length >= 2)
        let pattern = #"<s>|</s>|<unk>|<pad>|\s*<mask>|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#
        let regex = try NSRegularExpression(pattern: pattern)
        var tokens: [Int32] = []
        for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let range = Range(match.range, in: text) else { continue }
            let piece = String(text[range])
            let special = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            if ["<s>", "</s>", "<unk>", "<pad>", "<mask>"].contains(special), let id = vocabulary[special] {
                tokens.append(id)
            } else {
                var parts = piece.utf8.map { byteCharacters[$0]! }
                while parts.count > 1 {
                    var bestRank = Int.max
                    var bestIndex: Int?
                    for index in 0..<(parts.count - 1) {
                        if let rank = ranks[parts[index] + " " + parts[index + 1]], rank < bestRank {
                            bestRank = rank; bestIndex = index
                        }
                    }
                    guard let index = bestIndex else { break }
                    let left = parts[index], right = parts[index + 1]
                    var merged: [String] = []
                    var cursor = 0
                    while cursor < parts.count {
                        if cursor + 1 < parts.count, parts[cursor] == left, parts[cursor + 1] == right {
                            merged.append(left + right); cursor += 2
                        } else {
                            merged.append(parts[cursor]); cursor += 1
                        }
                    }
                    parts = merged
                }
                tokens.append(contentsOf: parts.map { vocabulary[$0] ?? 3 })
            }
        }
        let truncated = tokens.count > length - 2
        var ids: [Int32] = [0] + Array(tokens.prefix(length - 2)) + [2]
        var mask = Array(repeating: Int32(1), count: ids.count)
        ids += Array(repeating: 1, count: length - ids.count)
        mask += Array(repeating: 0, count: length - mask.count)
        return Encoding(ids: ids, mask: mask, truncated: truncated)
    }
}
