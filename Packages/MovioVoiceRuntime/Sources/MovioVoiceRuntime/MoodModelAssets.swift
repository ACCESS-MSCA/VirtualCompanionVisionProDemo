import Foundation
import CryptoKit

struct MoodModelAssets {
    struct Manifest: Decodable {
        let repository: String
        let revision: String
        let files: [String: String]
    }

    static let revision = "ab958ae95554b60243238ec5880baa63b3b66d44"

    static var directory: URL {
        URL.applicationSupportDirectory.appendingPathComponent("Movio/GoEmotions/\(revision)", isDirectory: true)
    }

    static func download(progress: @Sendable (String) async -> Void) async throws -> URL {
        guard let url = Bundle.module.url(forResource: "mood-manifest", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        guard manifest.revision == revision else { throw CocoaError(.coderInvalidValue) }
        let root = directory
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var excluded = root
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try excluded.setResourceValues(values)
        for (index, name) in manifest.files.keys.sorted().enumerated() {
            try Task.checkCancellation()
            let target = root.appendingPathComponent(name)
            let expected = manifest.files[name]!
            if FileManager.default.fileExists(atPath: target.path), try checksum(target) == expected { continue }
            await progress("Downloading mood model (\(index + 1)/\(manifest.files.count))…")
            let remote = URL(string: "https://huggingface.co/\(manifest.repository)/resolve/\(revision)/\(name)")!
            var request = URLRequest(url: remote)
            request.timeoutInterval = 600
            let (temporary, response) = try await URLSession.shared.download(for: request)
            defer { try? FileManager.default.removeItem(at: temporary) }
            guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                  try checksum(temporary) == expected else {
                throw CocoaError(.fileReadCorruptFile)
            }
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            // The old cache survives until the complete replacement is verified.
            if FileManager.default.fileExists(atPath: target.path) {
                _ = try FileManager.default.replaceItemAt(target, withItemAt: temporary)
            } else {
                try FileManager.default.moveItem(at: temporary, to: target)
            }
        }
        return root
    }

    private static func checksum(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var digest = SHA256()
        while let data = try handle.read(upToCount: 1024 * 1024), !data.isEmpty { digest.update(data: data) }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
