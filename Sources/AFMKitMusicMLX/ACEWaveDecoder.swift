// Swift adaptation of the ACE Music V1 Flash MLX audio decoder and inverse STFT.
// Upstream ACE-Music/ACE-Music-V1-Flash, Apache-2.0. This implementation uses
// MLX's native transposed convolution and returns stereo frames directly.
import Darwin
import Foundation
import MLX
import Metal

/// Converts 25 Hz DiT latents into interleaved, unnormalized 48 kHz stereo PCM.
/// One decoder belongs to the serial inference context that owns its MLX arrays.
final class ACEWaveDecoder {
    private struct Config: Decodable {
        let width: Int
        let latent_channels: Int
        let fft_size: Int
        let hop_size: Int
        let samples_per_latent: Int
        let chunk_frames: Int
        let chunk_overlap: Int
    }

    private struct Failure: LocalizedError {
        let detail: String
        init(_ detail: String) { self.detail = detail }
        var errorDescription: String? { "ACE Music audio decoder: " + detail }
    }

    private static let strides = [(1, 1), (2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]
    private let config: Config
    private let weights: [String: MLXArray]
    private let window: MLXArray

    init(assets: URL) throws {
        guard assets.isFileURL else { throw Failure("Expected a local decoder directory.") }
        let data = try Data(contentsOf: assets.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Config.self, from: data)
        guard config.width == 128, config.latent_channels == 128,
              config.fft_size == 4096, config.hop_size == 480, config.samples_per_latent == 1920,
              (1...256).contains(config.chunk_frames),
              (0..<config.chunk_frames).contains(config.chunk_overlap) else {
            throw Failure("Unsupported latent dimensions or chunk geometry.")
        }
        self.config = config
        let loaded = try loadArrays(url: assets.appendingPathComponent("weights.safetensors"))
        try Self.validate(loaded, width: config.width)
        var prepared = loaded.mapValues { $0.asType(.float16) }
        // The reference recommends direct FP16 convolution for these maps.
        // Reverse the 3x3 weights once, then use flip=true to select MLX's
        // direct path without changing process-wide Winograd settings.
        for i in Self.strides.indices {
            let key = Self.blockName(i) + ".conv1.weight"
            prepared[key] = prepared[key]![0..., .stride(by: -1), .stride(by: -1)]
        }
        // For frequency-only upsampling, pack each subpixel phase into the
        // output channels once. This avoids convolving a zero-inserted input.
        for (index, stride) in Self.strides.enumerated() where stride.0 == 1 && stride.1 > 1 {
            let key = Self.blockName(index) + ".transposed_conv.weight"
            if let packed = Self.phaseKernel(prepared[key]!, stride: stride.1) {
                prepared[key] = packed
            }
        }
        weights = prepared
        let angle = MLXArray.arange(4096, dtype: .float32) * (Float.pi / 2048)
        window = 0.5 - 0.5 * MLX.cos(angle)
        try checkedEval(Array(weights.values) + [window])
    }

    private static func blockName(_ i: Int) -> String {
        i == 0 ? "pre_split_block" : "decoder_stream.\(i - 1)"
    }

    // Validate the checkpoint before any convolution or custom kernel can read a tensor.
    private static func validate(_ weights: [String: MLXArray], width: Int) throws {
        func tensor(_ name: String, _ dims: [Int]) throws -> [Int] {
            guard let array = weights[name], array.ndim == dims.count,
                  zip(array.shape, dims).allSatisfy({ $0 > 0 && ($1 == -1 || $0 == $1) }) else {
                throw Failure("Missing or incompatible tensor \(name).")
            }
            return array.shape
        }
        func vector(_ name: String, _ n: Int) throws {
            guard weights[name]?.size == n else { throw Failure("Expected \(n) values in \(name).") }
        }
        func snake(_ name: String, _ n: Int) throws {
            try vector(name + ".alpha", n)
            try vector(name + ".inverse_beta", n)
        }
        func layer(_ name: String, _ shape: [Int]) throws -> [Int] {
            let dims = try tensor(name + ".weight", shape)
            try vector(name + ".bias", dims[0])
            return dims
        }

        let base = "bottleneck_block"
        try snake(base + ".act", 128)
        let hidden = try layer(base + ".conv1", [-1, 128])[0]
        try snake(base + ".act2", hidden)
        _ = try layer(base + ".conv2", [64 * width, hidden])
        _ = try layer(base + ".shortcut", [64 * width, 128])
        var channels = 8 * width
        var bins = 8
        for (i, stride) in strides.enumerated() {
            let name = blockName(i)
            try snake(name + ".act", bins)
            let out = try layer(name + ".projection", [-1, channels])[0]
            _ = try layer(name + ".conv1", [out, 3, 3, channels])
            let shape = try layer(name + ".transposed_conv", [out, -1, -1, out])
            guard shape[1] >= stride.0, shape[2] >= stride.1,
                  (shape[1] - stride.0).isMultiple(of: 2),
                  (shape[2] - stride.1).isMultiple(of: 2),
                  i != 0 || out.isMultiple(of: 2) else {
                throw Failure("Invalid upsampling geometry for \(name).")
            }
            bins *= stride.1
            channels = i == 0 ? out / 2 : out
        }
        _ = try layer("output_conv", [2, 7, 7, channels])
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        matmul(x, weights[name + ".weight"]!.T) + weights[name + ".bias"]!.reshaped(-1)
    }

    // The large maps use one activation parameter per frequency, shared across channels.
    private static let frequencySnake = MLXFast.metalKernel(
        name: "afm_ace_wave_snake", inputNames: ["x", "alpha", "invBeta"], outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            if (i >= SIZE) return;
            uint f = (i / CHANNELS) % BINS;
            float a = float(x[i]);
            float s = metal::sin(a * float(alpha[f]));
            y[i] = a + float(invBeta[f]) * s * s;
            """
    )

    private func snake(_ x: MLXArray, _ name: String) -> MLXArray {
        let alpha = weights[name + ".alpha"]!
        let beta = weights[name + ".inverse_beta"]!
        if x.ndim == 3 {
            return x + beta.reshaped(-1) * (x * alpha.reshaped(-1)).sin().square()
        }
        return Self.frequencySnake(
            [x, alpha, beta], template: [("SIZE", x.size), ("CHANNELS", x.dim(3)), ("BINS", x.dim(2))],
            grid: (x.size, 1, 1), threadGroup: (256, 1, 1), outputShapes: [x.shape], outputDTypes: [.float16]
        )[0]
    }

    /// A [C, 3, 2*S, C] transposed kernel has two input bins per phase.
    /// Reverse the two spatial axes for correlation, preserving phase order.
    static func phaseKernel(_ weight: MLXArray, stride: Int) -> MLXArray? {
        guard weight.ndim == 4, stride == 2 || stride == 4,
              weight.dim(1) == 3, weight.dim(2) == 2 * stride,
              weight.dim(0) == weight.dim(3) else { return nil }
        let c = weight.dim(0)
        let phases = weight.reshaped(c, 3, 2, stride, c).transposed(3, 0, 1, 2, 4)
        return phases[0..., 0..., .stride(by: -1), .stride(by: -1), 0...]
            .reshaped(stride * c, 3, 2, c)
    }

    static func upsample(_ x: MLXArray, kernel: MLXArray, stride: (Int, Int)) -> MLXArray {
        let (st, sf) = stride
        let channels = kernel.dim(3)
        if kernel.dim(0) != channels {
            // Padding adds one bin. Drop half of it from each edge after
            // interleaving phases to match the original symmetric padding.
            let width = x.dim(2) * sf
            let expanded = conv2d(x, kernel, padding: 1)
                .reshaped(x.dim(0), x.dim(1), width + sf, channels)
            return expanded[0..., 0..., (sf / 2)..<(width + sf / 2), 0...]
        }
        return convTransposed2d(
            x, kernel, stride: [st, sf],
            padding: [(kernel.dim(1) - st) / 2, (kernel.dim(2) - sf) / 2]
        )
    }

    private func block(_ x: MLXArray, _ i: Int) throws -> MLXArray {
        let name = Self.blockName(i)
        let (st, sf) = Self.strides[i]
        let batch = x.dim(0), time = x.dim(1), bins = x.dim(2)
        let kernel = weights[name + ".transposed_conv.weight"]!
        let channels = kernel.dim(3)
        let shortcut = linear(x, name + ".projection") + weights[name + ".transposed_conv.bias"]!.reshaped(-1)
        let act = name + ".act"
        let conv = convGeneral(snake(x, act), weights[name + ".conv1.weight"]!, padding: 1, flip: true)
        let hidden = snake(conv + weights[name + ".conv1.bias"]!.reshaped(-1), act)
        try checkedEval(shortcut, hidden)
        let expanded = Self.upsample(hidden, kernel: kernel, stride: (st, sf))
        // A nearest-neighbor residual broadcasts across both new sub-pixel axes.
        let phases = expanded.reshaped(batch, time, st, bins, sf, channels)
        let sum = phases + shortcut.reshaped(batch, time, 1, bins, 1, channels)
        let result = sum.reshaped(batch, time * st, bins * sf, channels)
        try checkedEval(result)
        return result
    }

    /// Each output thread gathers at most nine overlapping Hann windows. Applying
    /// the half-window offset here keeps the first sample centered at frame zero.
    private static let synthesize = MLXFast.metalKernel(
        name: "afm_ace_wave_istft", inputNames: ["signal", "hann"], outputNames: ["pcm"],
        source: """
            uint i = thread_position_in_grid.x;
            if (i >= SAMPLES * 2) return;
            int sampleIndex = int(i >> 1) + 2048;
            int channelBase = (i & 1) * FRAME_COUNT;
            int last = metal::min(int(FRAME_COUNT) - 1, sampleIndex / 480);
            float x = 0.0f, energy = 0.0f;
            for (int frame = last; frame >= 0; --frame) {
                int k = sampleIndex - 480 * frame;
                if (k >= 4096) break;
                float w = hann[k];
                x += w * signal[(channelBase + frame) * 4096 + k];
                energy += w * w;
            }
            pcm[i] = x / energy;
            """
    )

    private func decodeChunk(_ latent: MLXArray, trim: Int) throws -> [Float] {
        let count = latent.dim(0)
        let input = latent.asType(.float16).reshaped(1, count, 128)
        let base = "bottleneck_block"
        let first = linear(snake(input, base + ".act"), base + ".conv1")
        let second = linear(snake(first, base + ".act2"), base + ".conv2")
        let projection = second + linear(input, base + ".shortcut")
        let shared = try block(projection.reshaped(1, count, 8 * config.width, 8).swappedAxes(2, 3), 0)
        var x = concatenated(shared.split(parts: 2, axis: -1), axis: 0)
        for i in 1..<Self.strides.count {
            try Task.checkCancellation()
            x = try block(x, i)
            if i == 3, trim > 0 {
                // Four output frames per latent. No later block expands time.
                // Leave 20 frames for the remaining convolutions and inverse STFT.
                x = contiguous(x[0..., trim..<(x.dim(1) - trim), 0..., 0...])
            }
        }
        var spectra = conv2d(x, weights["output_conv.weight"]!, padding: 3) + weights["output_conv.bias"]!.reshaped(2)
        if trim > 0 {
            spectra = padded(spectra, widths: [0, [trim, trim], 0, 0])
        }
        let frames = count * 4
        let samples = count * config.samples_per_latent
        // The decoder predicts bins 0...2047. The Nyquist coefficient is zero.
        let (real, imag) = spectra.asType(.float32).split(axis: -1)
        let bins = real.reshaped(2, frames, 2048) + imag.reshaped(2, frames, 2048).asImaginary()
        let signal = MLXFFT.irfft(padded(bins, widths: [0, 0, [0, 1]]), n: 4096)
        let pcm = Self.synthesize(
            [signal, window], template: [("FRAME_COUNT", frames), ("SAMPLES", samples)],
            grid: (2 * samples, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[samples, 2]], outputDTypes: [.float32]
        )[0]
        try checkedEval(pcm)
        let audio = pcm.asArray(Float.self)
        guard audio.allSatisfy({ $0.isFinite }) else { throw Failure("Non-finite samples in audio.") }
        return audio
    }

    /// A point-in-time estimate after loading the other stages. Fail closed if unavailable.
    private static func availableMemory() -> UInt64 {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size
            / MemoryLayout<integer_t>.size)
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        let status = withUnsafeMutablePointer(to: &stats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return 0 }
        return (UInt64(stats.free_count) + UInt64(stats.inactive_count)) * UInt64(getpagesize())
    }

    /// Coalesce pairs of full windows on Macs with enough unified memory.
    /// The kept samples still have the same 16-frame margin on either side.
    static func chunkSize(total: Int, chunk: Int, overlap: Int, memory: UInt64, available: UInt64,
                          staged: Bool = false) -> Int {
        guard !staged, memory >= 48 << 30, available >= 8 << 30, chunk == 128, overlap == 32,
              total >= 2 * chunk - overlap, (total - overlap).isMultiple(of: 2 * (chunk - overlap))
        else { return chunk }
        return 2 * chunk - overlap
    }

    // ACE Music V1 Flash v0.4.4 (bfce863), backend/mlx/audio_decoder.py.
    // This decoder is single-window FP16. Its flipped 3x3 kernels force direct
    // convolution without changing global MLX settings. Never change the grid
    // for radio streams, partial reads, retakes or different model geometries.
    static func compactGrid(offline: Bool, chunk: Int, overlap: Int, device: String?) -> Bool {
        offline && chunk == 128 && overlap == 32 && device == "Apple M4 Pro"
    }

    func decode(_ latent: MLXArray, staged: Bool = false, offline: Bool = false, progress: NativeACEMusic.ProgressHandler? = nil) throws -> [Float] {
        guard latent.ndim == 2, latent.dim(1) == 128 else { throw Failure("Expected [frames, 128] latents.") }
        let total = latent.dim(0)
        guard total > 0 else { return [] }
        let chunk = Self.chunkSize(total: total, chunk: config.chunk_frames, overlap: config.chunk_overlap,
                                   memory: ProcessInfo.processInfo.physicalMemory, available: Self.availableMemory(),
                                   staged: staged)
        let compact = offline && Self.compactGrid(offline: offline, chunk: chunk, overlap: config.chunk_overlap,
                                                    device: MTLCreateSystemDefaultDevice()?.name)
        let overlap = compact ? 20 : config.chunk_overlap
        let hop = chunk - overlap
        ACEBufferPool.trace("wave window \(chunk) hop \(hop)")
        let last = max(0, total - chunk)
        let elements = 2 * config.samples_per_latent
        var pcm: [Float] = []
        pcm.reserveCapacity(total * elements)
        var start = 0
        progress?(.decoding(0, total))
        while true {
            try Task.checkCancellation()
            let end = min(total, start + chunk)
            let trim = compact && start != 0 && start != last ? 20 : 0
            let audio = try decodeChunk(latent[start..<end], trim: trim)
            // The last chunk is aligned to the end and can overlap more than the normal margin.
            let skip = pcm.count - start * elements
            let limit = audio.count - (start == last ? 0 : (overlap / 2) * elements)
            pcm.append(contentsOf: audio[skip..<limit])
            progress?(.decoding(pcm.count / elements, total))
            if start == last { break }
            start = min(start + hop, last)
        }
        return pcm
    }
}
