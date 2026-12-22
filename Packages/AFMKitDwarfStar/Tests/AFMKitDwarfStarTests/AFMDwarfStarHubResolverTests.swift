import XCTest
@testable import AFMKitDwarfStar

final class AFMDwarfStarHubResolverTests: XCTestCase {
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    func testLegacyWeightCopiesOnlyAPrefixAndChecksEqualLengthBlobs() async throws {
        typealias Transfer = AFMDwarfStarResumableDownload
        let root = try temporaryDirectory()
        let blob = root.appendingPathComponent("weight")
        let partial = blob.appendingPathExtension("incomplete")
        try Data("abc".utf8).write(to: blob)
        let old = try FileHandle(forWritingTo: blob)
        defer { try? old.close() }
        XCTAssertFalse(try Transfer.prepareWeight(blob: blob, partial: partial, expectedBytes: 4, expectedSHA256: nil))
        try old.seekToEnd()
        try old.write(contentsOf: Data("d".utf8))
        XCTAssertEqual(try Data(contentsOf: partial), Data("abc".utf8))
        let writer = try await Transfer.acquireWriter(
            partial: partial, cachedArtifact: blob, expectedBytes: 4, reuseBySize: false)
        XCTAssertNotNil(writer)
        defer { try? writer?.close() }
        let hash = try Transfer.sha256(blob)
        XCTAssertEqual(Transfer.normalizeSHA256(hash.uppercased()), hash)
        XCTAssertNil(Transfer.normalizeSHA256(String(repeating: "a", count: 40)))
        XCTAssertTrue(try Transfer.prepareWeight(blob: blob, partial: partial, expectedBytes: 4, expectedSHA256: hash))
        try Data("xxxx".utf8).write(to: blob)
        XCTAssertFalse(try Transfer.prepareWeight(blob: blob, partial: partial, expectedBytes: 4, expectedSHA256: hash))
    }

    func testUpgradeIsolatesWritersAndReusesCompletedLegacySnapshot() throws {
        let old = try temporaryDirectory()
        let current = AFMDwarfStarHubResolver(cacheDirectory: old).downloadDirectory
        XCTAssertNotEqual(current.standardizedFileURL, old.standardizedFileURL)
        try FileManager.default.createDirectory(at: current, withIntermediateDirectories: true)
        let legacy = old.appendingPathComponent("model.gguf")
        let snapshot = current.appendingPathComponent("model.gguf")
        let interrupted = old.appendingPathComponent("model.incomplete")
        try Data("legacy".utf8).write(to: interrupted)
        let partial = current.appendingPathComponent("model.incomplete")
        let segment = partial.appendingPathExtension("xet-segment")
        XCTAssertEqual(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: partial, segment: segment, expectedBytes: 5), 0)
        XCTAssertEqual(try Data(contentsOf: interrupted), Data("legacy".utf8))
        try Data("model".utf8).write(to: legacy)
        XCTAssertEqual(AFMDwarfStarHubResolver.completedArtifact(
            current: snapshot, legacy: legacy, size: 5), legacy)
        try Data("newer".utf8).write(to: snapshot)
        XCTAssertEqual(AFMDwarfStarHubResolver.completedArtifact(
            current: snapshot, legacy: legacy, size: 5), snapshot)
    }

    func testSegmentCleanupNeverRemovesDirectories() throws {
        let directory = try temporaryDirectory()
        let segment = directory.appendingPathComponent("model.xet-segment", isDirectory: true)
        try FileManager.default.createDirectory(at: segment, withIntermediateDirectories: false)
        let file = segment.appendingPathComponent("keep")
        try Data("keep".utf8).write(to: file)
        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.takeSegmentForAppend(segment))
        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: directory.appendingPathComponent("model.incomplete"), segment: segment, expectedBytes: 4096))
        XCTAssertEqual(try Data(contentsOf: file), Data("keep".utf8))
    }

    func testInterruptedSegmentCopyResumesAtLastPersistedByte() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let segment = partial.appendingPathExtension("xet-segment")
        try Data("ab".utf8).write(to: partial)
        try Data("cdef".utf8).write(to: segment)
        let input = try AFMDwarfStarResumableDownload.takeSegmentForAppend(segment)
        let output = try FileHandle(forWritingTo: partial)
        try output.seekToEnd()
        try output.write(contentsOf: XCTUnwrap(input.read(upToCount: 2)))
        try output.close()
        try input.close()

        // An interrupted transfer left "abcd". Reappending the old "cdef"
        // would still fit within ten bytes and silently duplicate "cd".
        XCTAssertEqual(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: partial, segment: segment, expectedBytes: 10), 4)
        try Data("efghij".utf8).write(to: segment)
        XCTAssertEqual(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: partial, segment: segment, expectedBytes: 10), 10)
        XCTAssertEqual(try Data(contentsOf: partial), Data("abcdefghij".utf8))
    }

    func testConcurrentResolversPublishOnlyOnce() async throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("shared.incomplete")
        let blob = directory.appendingPathComponent("model.blob")
        let snapshot = directory.appendingPathComponent("model.gguf")
        let payload = Data("model".utf8)
        let size = Int64(payload.count)
        let writers = try await withThrowingTaskGroup(of: Int.self) { group in
            for _ in 0..<8 {
                group.addTask {
                    guard let writer = try await AFMDwarfStarResumableDownload.acquireWriter(
                        partial: partial, cachedArtifact: snapshot, expectedBytes: size
                    ) else { return 0 }
                    defer { try? writer.close() }
                    try await Task.sleep(for: .milliseconds(25))
                    try payload.write(to: partial)
                    try AFMDwarfStarResumableDownload.publish(
                        partial: partial, blob: blob, expectedBytes: size, expectedSHA256: nil)
                    try FileManager.default.createSymbolicLink(at: snapshot, withDestinationURL: blob)
                    return 1
                }
            }
            var count = 0
            for try await n in group { count += n }
            return count
        }
        XCTAssertEqual(writers, 1)
        XCTAssertEqual(try Data(contentsOf: snapshot), payload)
        XCTAssertFalse(FileManager.default.fileExists(atPath: partial.path))
    }

    func testWaitingWriterCanBeCancelledAndRetry() async throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("shared.incomplete")
        let target = directory.appendingPathComponent("model.gguf")
        let holder = try await AFMDwarfStarResumableDownload.acquireWriter(
            partial: partial, cachedArtifact: target, expectedBytes: 4)
        let held = try XCTUnwrap(holder)
        let waiting = Task {
            try await AFMDwarfStarResumableDownload.acquireWriter(
                partial: partial, cachedArtifact: target, expectedBytes: 4)
        }
        try await Task.sleep(for: .milliseconds(25))
        waiting.cancel()
        do {
            _ = try await waiting.value
            XCTFail("A cancelled waiter acquired the locked download")
        } catch is CancellationError {}
        try held.close()
        let retry = try await AFMDwarfStarResumableDownload.acquireWriter(
            partial: partial, cachedArtifact: target, expectedBytes: 4)
        try XCTUnwrap(retry).close()
    }

    func testMissingSizePreservesExistingDownload() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let segment = partial.appendingPathExtension("xet-segment")
        try Data("mod".utf8).write(to: partial)
        try Data("el".utf8).write(to: segment)
        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.validatedSize(listed: nil, linked: nil))
        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.validatedSize(listed: nil, linked: -1))
        XCTAssertEqual(try AFMDwarfStarResumableDownload.validatedSize(listed: nil, linked: 5), 5)
        XCTAssertEqual(try AFMDwarfStarResumableDownload.validatedSize(listed: 5, linked: 0), 5)
        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: partial, segment: segment, expectedBytes: 0))
        XCTAssertEqual(try Data(contentsOf: partial), Data("mod".utf8))
        XCTAssertEqual(try Data(contentsOf: segment), Data("el".utf8))
    }

    func testOversizedPartialDiscardsItsStaleSegmentBeforeRestart() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let segment = partial.appendingPathExtension("xet-segment")
        try Data("modelmodel".utf8).write(to: partial)
        try Data("el".utf8).write(to: segment)
        XCTAssertEqual(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: partial, segment: segment, expectedBytes: 5), 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: partial.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: segment.path))
        try Data("mod".utf8).write(to: partial)
        try Data("stale".utf8).write(to: segment)
        XCTAssertEqual(try AFMDwarfStarResumableDownload.resumeOffset(
            partial: partial, segment: segment, expectedBytes: 5), 3)
        XCTAssertEqual(try Data(contentsOf: partial), Data("mod".utf8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: segment.path))
    }

    func testSelectorExcludesDSparkSupportArtifact() throws {
        let selected = try AFMDwarfStarHubSelector.selectModel(
            from: [
                .init(path: "DeepSeek-DSpark.gguf", size: 6_000),
                .init(path: "DeepSeek-main.gguf", size: 150_000)
            ],
            repositoryID: "owner/model",
            physicalMemory: 1_000_000)

        XCTAssertEqual(selected.path, "DeepSeek-main.gguf")
    }

    func testSelectorChoosesLargestModelThatFitsMemoryBudget() throws {
        let selected = try AFMDwarfStarHubSelector.selectModel(
            from: [
                .init(path: "q2.gguf", size: 20),
                .init(path: "q4.gguf", size: 70),
                .init(path: "q8.gguf", size: 95)
            ],
            repositoryID: "owner/model",
            physicalMemory: 100,
            memoryFraction: 0.8)

        XCTAssertEqual(selected.path, "q4.gguf")
    }

    func testExplicitFileOverridesMemorySelection() throws {
        let selected = try AFMDwarfStarHubSelector.selectModel(
            from: [
                .init(path: "small.gguf", size: 20),
                .init(path: "large.gguf", size: 95)
            ],
            repositoryID: "owner/model",
            requestedPath: "large.gguf",
            physicalMemory: 100)

        XCTAssertEqual(selected.path, "large.gguf")
    }

    func testSelectorRejectsRepositoryWithOnlySupportGGUF() {
        XCTAssertThrowsError(try AFMDwarfStarHubSelector.selectModel(
            from: [.init(path: "dspark-support.gguf", size: 10)],
            repositoryID: "owner/model")) { error in
                XCTAssertEqual(
                    error as? AFMDwarfStarHubSelectionError,
                    .noModelGGUF("owner/model"))
            }
    }

    func testAppendSegmentPreservesAndExtendsPartialDownload() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let segment = directory.appendingPathComponent("model.segment")
        try Data("first".utf8).write(to: partial)
        try Data("second".utf8).write(to: segment)

        try AFMDwarfStarResumableDownload.appendSegment(segment, to: partial, expectedBytes: 11)

        XCTAssertEqual(try Data(contentsOf: partial), Data("firstsecond".utf8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: segment.path))
    }

    func testAdoptSegmentMovesFirstRangeWithoutCopying() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let segment = directory.appendingPathComponent("model.segment")
        try Data("first-range".utf8).write(to: segment)

        try AFMDwarfStarResumableDownload.adoptSegment(segment, as: partial, expectedBytes: 100)

        XCTAssertEqual(try Data(contentsOf: partial), Data("first-range".utf8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: segment.path))
    }

    func testAdoptSegmentRecoversRangeLeftByInterruptedProcess() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let segment = directory.appendingPathComponent("model.segment")
        try Data("first".utf8).write(to: partial)
        try Data("-recovered".utf8).write(to: segment)

        try AFMDwarfStarResumableDownload.adoptSegment(segment, as: partial, expectedBytes: 100)

        XCTAssertEqual(try Data(contentsOf: partial), Data("first-recovered".utf8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: segment.path))
    }

    func testPublishRejectsTruncatedDownloadAndPreservesPartial() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let blob = directory.appendingPathComponent("model.gguf")
        try Data("short".utf8).write(to: partial)

        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.publish(
            partial: partial,
            blob: blob,
            expectedBytes: 100,
            expectedSHA256: nil))
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: blob.path))
    }

    func testPublishRejectsChecksumMismatchAndPreservesPartial() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let blob = directory.appendingPathComponent("model.gguf")
        try Data("payload".utf8).write(to: partial)

        XCTAssertThrowsError(try AFMDwarfStarResumableDownload.publish(
            partial: partial,
            blob: blob,
            expectedBytes: 7,
            expectedSHA256: String(repeating: "0", count: 64)))
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: blob.path))
    }

    func testPublishAtomicallyMovesVerifiedDownload() throws {
        let directory = try temporaryDirectory()
        let partial = directory.appendingPathComponent("model.incomplete")
        let blob = directory.appendingPathComponent("model.gguf")
        try Data("payload".utf8).write(to: partial)
        let digest = try AFMDwarfStarResumableDownload.sha256(partial)

        try AFMDwarfStarResumableDownload.publish(
            partial: partial,
            blob: blob,
            expectedBytes: 7,
            expectedSHA256: digest)

        XCTAssertFalse(FileManager.default.fileExists(atPath: partial.path))
        XCTAssertEqual(try Data(contentsOf: blob), Data("payload".utf8))
    }

    func testDetailedErrorIncludesUnderlyingFailure() {
        let underlying = NSError(
            domain: "download.transport",
            code: 42,
            userInfo: [NSLocalizedDescriptionKey: "connection reset"])
        let wrapper = NSError(
            domain: "download.wrapper",
            code: 1,
            userInfo: [NSUnderlyingErrorKey: underlying])

        let detail = AFMDwarfStarResumableDownload.detailedError(wrapper)

        XCTAssertTrue(detail.contains("download.wrapper"))
        XCTAssertTrue(detail.contains("download.transport"))
    }

    func testDwarfStarDetectionFollowsHuggingFaceSnapshotSymlink() throws {
        let directory = try temporaryDirectory()
        let blobs = directory.appendingPathComponent("blobs", isDirectory: true)
        let snapshot = directory.appendingPathComponent("snapshots/commit", isDirectory: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        let blob = blobs.appendingPathComponent("model-blob")
        try minimalGGUF(architecture: "deepseek4").write(to: blob)
        let link = snapshot.appendingPathComponent("model.gguf")
        try FileManager.default.createSymbolicLink(
            atPath: link.path,
            withDestinationPath: "../../blobs/model-blob")

        XCTAssertTrue(AFMDwarfStarCheckpointCatalog.isDwarfStarCompatibleGGUF(at: link))
        XCTAssertEqual(AFMDwarfStarCheckpointCatalog.ggufArchitecture(at: link), "deepseek4")
    }

    private func minimalGGUF(architecture: String) -> Data {
        var data = Data("GGUF".utf8)
        append(UInt32(3), to: &data)
        append(UInt64(0), to: &data) // tensor count
        append(UInt64(1), to: &data) // metadata count
        appendString("general.architecture", to: &data)
        append(UInt32(8), to: &data) // GGUF string value
        appendString(architecture, to: &data)
        return data
    }

    private func append<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var value = value.littleEndian
        withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
    }

    private func appendString(_ value: String, to data: inout Data) {
        let bytes = Data(value.utf8)
        append(UInt64(bytes.count), to: &data)
        data.append(bytes)
    }
}

extension AFMDwarfStarHubResolverTests {
    func testResumeRequiresExactSuffixBeforeAppending() {
        typealias Transfer = AFMDwarfStarResumableDownload
        XCTAssertTrue(Transfer.acceptsRange(status: 200, contentRange: nil, offset: 0, total: 40))
        XCTAssertTrue(Transfer.acceptsRange(status: 206, contentRange: "bytes 20-39/40", offset: 20, total: 40))
        XCTAssertFalse(Transfer.acceptsRange(status: 200, contentRange: nil, offset: 20, total: 40))
        for range in [nil, "bytes 19-39/40", "bytes 20-39/41", "bytes 20-38/40"] {
            XCTAssertFalse(Transfer.acceptsRange(status: 206, contentRange: range, offset: 20, total: 40))
        }
    }
}
