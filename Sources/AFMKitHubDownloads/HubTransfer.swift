import Foundation
import Darwin
import CryptoKit
#if Xet
import Xet
#endif

package struct AFMHubXetMetadata: Sendable {
    package init(fileID: String?, expectedBytes: Int64, expectedSHA256: String?) {
        self.fileID = fileID
        self.expectedBytes = expectedBytes
        self.expectedSHA256 = expectedSHA256
    }

    package let fileID: String?
    package let expectedBytes: Int64
    package let expectedSHA256: String?
}

package enum AFMHubDownloadError: LocalizedError {
    case missingXetMetadata(String)
    case invalidResponse(String)
    case rangeNotHonored(expectedOffset: Int64, statusCode: Int)
    case incompleteDownload(expected: Int64, actual: Int64)
    case checksumMismatch(expected: String, actual: String)

    package var errorDescription: String? {
        switch self {
        case .missingXetMetadata(let path):
            return "Hugging Face did not return Xet metadata for \(path)."
        case .invalidResponse(let detail):
            return "Invalid Hugging Face response: \(detail)"
        case .rangeNotHonored(let offset, let status):
            return "LFS fallback did not honor byte offset \(offset) (HTTP \(status)); the partial Xet download was preserved."
        case .incompleteDownload(let expected, let actual):
            return "Downloaded file size is \(actual) bytes; expected \(expected) bytes. The partial download was preserved."
        case .checksumMismatch(let expected, let actual):
            return "Downloaded file SHA-256 is \(actual); expected \(expected)."
        }
    }
}

package enum AFMHubResumableDownload {
    /// Keep a stable lock inode even when publication moves the partial to the blob.
    /// Opening the same sidecar from another process must wait for the first writer too.
    package static func acquireWriter(
        partial: URL,
        cachedArtifact: URL,
        expectedBytes: Int64,
        reuseBySize: Bool = true
    ) async throws -> FileHandle? {
        let lock = partial.appendingPathExtension("lock")
        while true {
            try Task.checkCancellation()
            let flags = O_CREAT | O_RDWR | O_EXLOCK | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW
            let descriptor = Darwin.open(lock.path, flags, 0o600)
            if descriptor >= 0 {
                let lease = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
                // The writer that just released the lock may have completed the snapshot.
                if reuseBySize && fileSize(cachedArtifact.resolvingSymlinksInPath()) == expectedBytes {
                    try lease.close()
                    return nil
                }
                return lease
            }
            let error = errno
            if error == EINTR { continue }
            guard error == EWOULDBLOCK else {
                throw POSIXError(POSIXErrorCode(rawValue: error) ?? .EIO)
            }
            try await Task.sleep(for: .milliseconds(100))
        }
    }

    /// A segment belongs to the old offset. Discard it first so an interrupted
    /// recovery can never reapply a suffix as the beginning of a new download.
    package static func resumeOffset(partial: URL, segment: URL, expectedBytes: Int64) throws -> Int64 {
        guard expectedBytes > 0 else {
            throw AFMHubDownloadError.invalidResponse("Missing a positive file size")
        }
        let persisted = fileSize(partial)
        if persisted > expectedBytes || fileSize(segment) > expectedBytes - persisted {
            try discardStaleFile(segment)
            if persisted > expectedBytes { try discardStaleFile(partial) }
        }
        try adoptSegment(segment, as: partial, expectedBytes: expectedBytes)
        return fileSize(partial)
    }

    package static func discardStaleFile(_ url: URL) throws {
        // Only unlink the stale cache file. Never recursively remove a directory.
        guard Darwin.unlink(url.path) != 0 else { return }
        let error = errno
        if error != ENOENT { throw POSIXError(POSIXErrorCode(rawValue: error) ?? .EIO) }
    }

    package static func validatedSize(listed: Int64?, linked: Int64?) throws -> Int64 {
        guard let size = linked.flatMap({ $0 > 0 ? $0 : nil }) ?? listed, size > 0 else {
            throw AFMHubDownloadError.invalidResponse("Missing a positive file size")
        }
        return size
    }

    package static func fetchXetMetadata(
        repositoryID: String,
        revision: String,
        path: String,
        expectedBytes: Int64?,
        token: String?,
        host: URL? = nil
    ) async throws -> AFMHubXetMetadata {
        let url = try resolveURL(repositoryID: repositoryID, revision: revision, path: path, host: host)
        var request = URLRequest(url: url)
        request.httpMethod = "HEAD"
        request.cachePolicy = .reloadIgnoringLocalCacheData
        if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        let delegate = NoRedirectDelegate()
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let (_, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw AFMHubDownloadError.invalidResponse("HEAD did not return HTTP metadata")
        }
        guard (200 ... 399).contains(http.statusCode) else {
            throw AFMHubDownloadError.invalidResponse("HEAD returned HTTP \(http.statusCode)")
        }
        let xetHash = http.value(forHTTPHeaderField: "X-Xet-Hash")?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let fileID = xetHash.flatMap { value -> String? in
            value.count == 64 && value.allSatisfy(\.isHexDigit) ? value : nil
        }
        let linkedSize = http.value(forHTTPHeaderField: "X-Linked-Size").flatMap(Int64.init)
        let linkedEtag = normalizeSHA256(http.value(forHTTPHeaderField: "X-Linked-Etag"))
        return AFMHubXetMetadata(
            fileID: fileID,
            expectedBytes: try validatedSize(listed: expectedBytes, linked: linkedSize),
            expectedSHA256: linkedEtag)
    }

    #if Xet
    package static func downloadXetRange(
        metadata: AFMHubXetMetadata,
        repositoryID: String,
        revision: String,
        offset: Int64,
        segmentURL: URL,
        token: String?
    ) async throws {
        guard offset < metadata.expectedBytes else { return }
        guard let fileID = metadata.fileID else {
            throw AFMHubDownloadError.missingXetMetadata(repositoryID)
        }
        guard let refreshURL = URL(
            string: "https://huggingface.co/api/models/\(repositoryID)/xet-read-token/\(revision)"
        ) else {
            throw AFMHubDownloadError.invalidResponse("invalid Xet refresh URL")
        }
        var configuration = XetDownloader.Configuration.default
        configuration.readTimeout = 600
        configuration.idleTimeout = 300
        configuration.enableMultipath = false
        _ = try await Xet.withDownloader(
            refreshURL: refreshURL,
            hubToken: token,
            configuration: configuration
        ) { downloader in
            try await downloader.download(
                fileID,
                byteRange: UInt64(offset)..<UInt64(metadata.expectedBytes),
                to: segmentURL)
        }
    }
    #endif

    // A partial must only be extended with the exact suffix of this object.
    package static func acceptsRange(status: Int, contentRange: String?, offset: Int64, total: Int64) -> Bool {
        guard offset >= 0, offset < total else { return false }
        if status == 200 { return offset == 0 }
        return status == 206 && contentRange?.lowercased() == "bytes \(offset)-\(total - 1)/\(total)"
    }

    package static func downloadLFSRange(
        repositoryID: String,
        revision: String,
        path: String,
        destination: URL,
        offset: Int64,
        expectedBytes: Int64,
        token: String?,
        host: URL? = nil,
        progress: @escaping @Sendable (Int64) -> Void
    ) async throws {
        let url = try resolveURL(repositoryID: repositoryID, revision: revision, path: path, host: host)
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
        if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        let delegate = CacheLocalDataDelegate(
            destination: destination,
            offset: offset,
            expectedBytes: expectedBytes,
            progress: progress)
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        try await delegate.run(request: request, session: session)
    }

    package static func appendSegment(_ segment: URL, to partial: URL, expectedBytes: Int64) throws {
        guard FileManager.default.fileExists(atPath: segment.path) else { return }
        let partialSize = fileSize(partial)
        let remaining = max(expectedBytes - partialSize, 0)
        let segmentSize = fileSize(segment)
        guard segmentSize <= remaining else {
            throw AFMHubDownloadError.incompleteDownload(
                expected: expectedBytes,
                actual: partialSize + segmentSize)
        }
        if !FileManager.default.fileExists(atPath: partial.path) {
            FileManager.default.createFile(atPath: partial.path, contents: nil)
        }
        let output = try FileHandle(forWritingTo: partial)
        defer { try? output.close() }
        try output.seekToEnd()
        let input = try takeSegmentForAppend(segment)
        defer { try? input.close() }
        while let data = try input.read(upToCount: 8 * 1024 * 1024), !data.isEmpty {
            try output.write(contentsOf: data)
        }
    }

    /// An open descriptor keeps the bytes readable after unlink. If the process
    /// stops mid-copy, only the contiguous prefix remains on disk. The next
    /// range starts at its actual size, so the same bytes cannot be appended twice.
    package static func takeSegmentForAppend(_ segment: URL) throws -> FileHandle {
        let input = try FileHandle(forReadingFrom: segment)
        do {
            try discardStaleFile(segment)
            return input
        } catch {
            try? input.close()
            throw error
        }
    }

    package static func adoptSegment(_ segment: URL, as partial: URL, expectedBytes: Int64) throws {
        guard FileManager.default.fileExists(atPath: segment.path) else { return }
        guard try segment.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw AFMHubDownloadError.invalidResponse("Unexpected segment file type")
        }
        if fileSize(partial) == 0 {
            if FileManager.default.fileExists(atPath: partial.path) {
                try discardStaleFile(partial)
            }
            guard fileSize(segment) <= expectedBytes else {
                throw AFMHubDownloadError.incompleteDownload(
                    expected: expectedBytes,
                    actual: fileSize(segment))
            }
            try FileManager.default.moveItem(at: segment, to: partial)
        } else {
            try appendSegment(segment, to: partial, expectedBytes: expectedBytes)
        }
    }

    /// Called with the writer lease. Older clients may still be appending to
    /// the original inode, so clone or copy it instead of renaming it in place.
    package static func prepareWeight(
        blob: URL, partial: URL, expectedBytes: Int64, expectedSHA256: String?
    ) throws -> Bool {
        let fm = FileManager.default
        let size = fileSize(blob)
        if size == expectedBytes {
            if let expectedSHA256 {
                if try sha256(blob) == expectedSHA256 { return true }
                // Replace the corrupt blob only after a verified transfer.
            } else {
                return true
            }
        }
        if fileSize(partial) > expectedBytes { try discardStaleFile(partial) }
        if size > 0, size < expectedBytes, !fm.fileExists(atPath: partial.path) {
            let copy = partial.appendingPathExtension("copy")
            try discardStaleFile(copy)
            defer { try? discardStaleFile(copy) }
            try fm.copyItem(at: blob, to: copy)
            let handle = try FileHandle(forWritingTo: copy)
            defer { try? handle.close() }
            // Only adopt the prefix observed before copy began.
            guard try handle.seekToEnd() >= UInt64(size) else {
                throw AFMHubDownloadError.invalidResponse("Legacy weight changed during migration.")
            }
            try handle.truncate(atOffset: UInt64(size))
            try fm.moveItem(at: copy, to: partial)
        }
        return false
    }

    package static func publish(
        partial: URL,
        blob: URL,
        expectedBytes: Int64,
        expectedSHA256: String?
    ) throws {
        let actual = fileSize(partial)
        guard actual == expectedBytes else {
            throw AFMHubDownloadError.incompleteDownload(expected: expectedBytes, actual: actual)
        }
        if let expectedSHA256 {
            let actualSHA256 = try sha256(partial)
            guard actualSHA256 == expectedSHA256 else {
                throw AFMHubDownloadError.checksumMismatch(
                    expected: expectedSHA256,
                    actual: actualSHA256)
            }
        }
        if FileManager.default.fileExists(atPath: blob.path) {
            _ = try FileManager.default.replaceItemAt(blob, withItemAt: partial)
        } else {
            try FileManager.default.moveItem(at: partial, to: blob)
        }
    }

    package static func fileSize(_ url: URL) -> Int64 {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attributes[.size] as? NSNumber else { return 0 }
        return size.int64Value
    }

    package static func sha256(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let data = try handle.read(upToCount: 8 * 1024 * 1024), !data.isEmpty {
            hasher.update(data: data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    package static func detailedError(_ error: Error) -> String {
        var parts = [String(reflecting: error)]
        var current = error as NSError
        var seen = Set<ObjectIdentifier>()
        while let underlying = current.userInfo[NSUnderlyingErrorKey] as? NSError,
              seen.insert(ObjectIdentifier(underlying)).inserted {
            parts.append(String(reflecting: underlying))
            current = underlying
        }
        return parts.joined(separator: " <- ")
    }

    private static func resolveURL(repositoryID: String, revision: String, path: String, host: URL?) throws -> URL {
        guard let base = host ?? URL(string: "https://huggingface.co") else {
            throw AFMHubDownloadError.invalidResponse("invalid Hugging Face base URL")
        }
        return path.split(separator: "/").reduce(
            base.appendingPathComponent(repositoryID)
                .appendingPathComponent("resolve")
                .appendingPathComponent(revision)
        ) { $0.appendingPathComponent(String($1)) }
    }

    package static func normalizeSHA256(_ value: String?) -> String? {
        guard var value else { return nil }
        value = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.hasPrefix("W/") { value.removeFirst(2) }
        value = value.trimmingCharacters(in: CharacterSet(charactersIn: "\""))
        guard value.count == 64, value.allSatisfy(\.isHexDigit) else { return nil }
        return value.lowercased()
    }
}

private final class NoRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

private final class CacheLocalDataDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let destination: URL
    private let offset: Int64
    private let expectedBytes: Int64
    private let progress: @Sendable (Int64) -> Void
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Void, Error>?
    private var handle: FileHandle?
    private var received: Int64 = 0
    private var responseError: Error?

    init(
        destination: URL,
        offset: Int64,
        expectedBytes: Int64,
        progress: @escaping @Sendable (Int64) -> Void
    ) {
        self.destination = destination
        self.offset = offset
        self.expectedBytes = expectedBytes
        self.progress = progress
    }

    func run(request: URLRequest, session: URLSession) async throws {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                lock.withLock { self.continuation = continuation }
                session.dataTask(with: request).resume()
            }
        } onCancel: {
            session.invalidateAndCancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            responseError = AFMHubDownloadError.invalidResponse("GET did not return HTTP metadata")
            completionHandler(.cancel)
            return
        }
        guard (200 ... 299).contains(http.statusCode) else {
            responseError = AFMHubDownloadError.invalidResponse("GET returned HTTP \(http.statusCode)")
            completionHandler(.cancel)
            return
        }
        guard AFMHubResumableDownload.acceptsRange(status: http.statusCode,
            contentRange: http.value(forHTTPHeaderField: "Content-Range"), offset: offset, total: expectedBytes) else {
            responseError = AFMHubDownloadError.rangeNotHonored(
                expectedOffset: offset,
                statusCode: http.statusCode)
            completionHandler(.cancel)
            return
        }
        do {
            if !FileManager.default.fileExists(atPath: destination.path) {
                FileManager.default.createFile(atPath: destination.path, contents: nil)
            }
            let handle = try FileHandle(forWritingTo: destination)
            guard try handle.seekToEnd() == UInt64(offset) else {
                try handle.close()
                throw AFMHubDownloadError.invalidResponse("Partial file size changed during transfer.")
            }
            self.handle = handle
            completionHandler(.allow)
        } catch {
            responseError = error
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do {
            guard let handle, Int64(data.count) <= expectedBytes - offset - received else {
                throw AFMHubDownloadError.invalidResponse("Response exceeds the requested byte range.")
            }
            try handle.write(contentsOf: data)
            received += Int64(data.count)
            progress(min(offset + received, expectedBytes))
        } catch {
            responseError = error
            dataTask.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        try? handle?.close()
        handle = nil
        let result = responseError ?? error
        let continuation = lock.withLock { () -> CheckedContinuation<Void, Error>? in
            defer { self.continuation = nil }
            return self.continuation
        }
        if let result { continuation?.resume(throwing: result) }
        else { continuation?.resume() }
    }
}
