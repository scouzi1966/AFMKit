import AFMKitMLX
import Foundation
import Metal
import MLX

/// One aligned Flash example in memory. Each 25 Hz music code corresponds to one
/// frame of 128 row-major acoustic values, before waveform decoding and gain.
public struct ACEDiTTrainingExample: Sendable {
    let codes: [Int]
    let latents: [Float]
    let caption, lyrics: String
    let bpm, meter: Int?
    let key: String?
    public var frameCount: Int { codes.count }

    public init(codes: [Int], latents: [Float], caption: String, lyrics: String = "",
                bpm: Int? = nil, key: String? = nil, meter: Int? = nil) throws {
        guard (2...20474).contains(codes.count), latents.count == codes.count * 128,
              codes.allSatisfy({ (0..<32768).contains($0) }), latents.allSatisfy(\.isFinite),
              caption.utf8.count + lyrics.utf8.count <= 63_000, (key?.utf8.count ?? 0) <= 128,
              !caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ACEDiTError("Expected aligned Flash music codes, finite acoustic latents and a caption.")
        }
        self.codes = codes
        self.latents = latents
        self.caption = caption
        self.lyrics = lyrics
        self.bpm = bpm
        self.key = key
        self.meter = meter
    }
}

/// Train a portable Flash sound LoRA on the Apple GPU. Keep the base weights
/// frozen and backpropagate only through the final block's three MLP projections.
public actor ACEDiTTrainer {
    static let projections = ["gate_proj", "up_proj", "down_proj"]

    public struct Configuration: Sendable {
        public var rank: Int
        public var steps: Int
        public var learningRate: Float
        public var excerptFrames: Int
        public var seed: UInt64

        public init(rank: Int = 8, steps: Int = 100, learningRate: Float = 0.0003,
                    excerptFrames: Int = 250, seed: UInt64 = 42) {
            self.rank = rank
            self.steps = steps
            self.learningRate = learningRate
            self.excerptFrames = excerptFrames
            self.seed = seed
        }

        public func validate() throws {
            guard (1...64).contains(rank), (1...100_000).contains(steps),
                  (0.0000001...0.01).contains(learningRate), (2...1500).contains(excerptFrames),
                  excerptFrames.isMultiple(of: 2) else {
                throw ACEDiTError("Check LoRA rank, steps, learning rate and even excerpt size.")
            }
        }
    }

    public enum Progress: Sendable {
        case preparing(completed: Int, total: Int)
        case baseline(loss: Float)
        case step(completed: Int, total: Int, loss: Float, probeLoss: Float?)
    }

    public struct Result: Sendable {
        /// Single file with standard LoRA tensors, scaling and public metadata.
        public let safetensors: Data
        public let adapter: ACEDiTAdapter
        public let initialProbeLoss: Float
        public let selectedProbeLoss: Float
        public let selectedStep: Int
        public let usedValidationExamples: Bool
        public var improved: Bool { selectedProbeLoss < initialProbeLoss }

        /// An explicit export only. Never replace another adapter.
        public func write(to url: URL) throws {
            guard url.isFileURL, url.pathExtension.lowercased() == "safetensors",
                  url.lastPathComponent.lowercased() != "adapter_model.safetensors" else {
                throw ACEDiTError("Choose a named .safetensors file. The adapter_model filename is reserved for PEFT folders.")
            }
            try Task.checkCancellation()
            try safetensors.write(to: url, options: .withoutOverwriting)
        }
    }

    public init() {}

    /// Select the best trained checkpoint on fixed, separately noised excerpts.
    /// Pass independent validation takes to measure transfer beyond the training set.
    public func train(modelDirectory: URL, examples: [ACEDiTTrainingExample],
                      validation: [ACEDiTTrainingExample] = [],
                      configuration: Configuration = .init(),
                      publication: ACEDiTAdapter.Publication? = nil,
                      progress: (@Sendable (Progress) -> Void)? = nil) throws -> Result {
        try Task.checkCancellation()
        try configuration.validate()
        guard modelDirectory.isFileURL, (1...64).contains(examples.count), validation.count <= 8,
              configuration.steps >= examples.count else {
            throw ACEDiTError("Provide a local Flash model, 1–64 examples, up to 8 validation takes and at least one step per example.")
        }
        guard MTLCreateSystemDefaultDevice() != nil else { throw ACEDiTError("Training requires a Metal GPU.") }
        try MLXMetalLibrary.ensureAvailable(verbose: false)
        return try Device.withDefaultDevice(.gpu) {
            try MLX.Stream.withNewDefaultStream(device: .gpu) {
                ACEBufferPool.begin()
                ACEBufferPool.trace("start LoRA training")
                defer {
                    ACEBufferPool.end()
                    ACEBufferPool.trace("end LoRA training")
                }
                return try autoreleasepool {
                    let all = examples + validation
                    progress?(.preparing(completed: 0, total: all.count))
                    try Task.checkCancellation()
                    let model = try ACEDiT(directory: modelDirectory.appendingPathComponent("dit"), staged: true)
                    let texts = try all.enumerated().map { index, example in
                        try Task.checkCancellation()
                        let text = try model.trainingText(example)
                        progress?(.preparing(completed: index + 1, total: all.count))
                        return text
                    }
                    model.releaseTextEncoders()
                    let run = TrainingRun(model: model, examples: all, texts: texts, trainingCount: examples.count,
                                          config: configuration)
                    return try run.fit(publication: publication, progress: progress)
                }
            }
        }
    }
}

private struct TrainingRun {
    let model: ACEDiT
    let examples: [ACEDiTTrainingExample]
    let texts: [MLXArray]
    let trainingCount: Int
    let config: ACEDiTTrainer.Configuration

    // A local SplitMix64 stream also seeds MLX noise. Never reseed inference.
    struct Generator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9e3779b97f4a7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
            z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
            return z ^ (z >> 31)
        }
    }

    struct Batch {
        let residual, target: MLXArray

        func loss(_ model: ACEDiT, _ factors: [MLXArray]) -> MLXArray {
            let error = model.trainingVelocity(residual, factors: factors) - target
            return (error * error).mean()
        }
    }

    func batch(_ index: Int, rng: inout Generator, fixedTime: Float? = nil) throws -> Batch {
        try Task.checkCancellation()
        let example = examples[index]
        let count = min(example.frameCount / 2 * 2, config.excerptFrames)
        let start = Int(rng.next() % UInt64(example.frameCount - count + 1))
        let codes = Array(example.codes[start..<(start + count)])
        let clean = MLXArray(Array(example.latents[(start * 128)..<((start + count) * 128)]), [count, 128])
        let noise = MLXRandom.normal(clean.shape, key: MLXRandom.key(rng.next()))
        let time = fixedTime ?? (0.05 + 0.9 * Float(rng.next() >> 40) / 16_777_216)
        // Flash integrates from pure noise at t=1 to the performance at t=0.
        let noisy = clean * (1 - time) + noise * time
        let target = noise - clean
        let residual = try model.trainingResidual(noisy, time: time, codes: codes, text: texts[index])
        try checkedEval(target)
        return Batch(residual: residual, target: target)
    }

    func probe(_ batches: [Batch], _ factors: [MLXArray]) throws -> Float {
        var total: Float = 0
        for batch in batches {
            try Task.checkCancellation()
            let loss = batch.loss(model, factors)
            try checkedEval(loss)
            total += loss.item(Float.self)
        }
        guard total.isFinite else { throw ACEDiTError("Non-finite probe loss. Check the training data and learning rate.") }
        return total / Float(batches.count)
    }

    func fit(publication: ACEDiTAdapter.Publication?,
             progress: (@Sendable (ACEDiTTrainer.Progress) -> Void)?) throws -> ACEDiTTrainer.Result {
        var rng = Generator(state: config.seed)
        var parameters = [MLXArray]()
        for name in ACEDiTTrainer.projections {
            let (input, output) = name == "down_proj" ? (6144, 2048) : (2048, 6144)
            parameters.append(MLXRandom.normal([config.rank, input], key: MLXRandom.key(rng.next())) / Float(input).squareRoot())
            parameters.append(MLXArray.zeros([output, config.rank]))
        }
        var first = parameters.map { MLXArray.zeros(like: $0) }
        var second = parameters.map { MLXArray.zeros(like: $0) }
        let heldOut = trainingCount < examples.count
        // Spread training probes across the dataset when no validation set is supplied.
        let count = min(trainingCount, 4)
        let indices = heldOut ? Array(trainingCount..<examples.count) : (0..<count).map { $0 * trainingCount / count }
        var probeRNG = Generator(state: config.seed ^ 0x617564696f)
        // The base error varies greatly with noise level. Use the same three
        // noise bands, excerpts and noise samples for every checkpoint.
        let probes = try indices.flatMap { index in
            try [Float(0.2), 0.5, 0.8].map { try batch(index, rng: &probeRNG, fixedTime: $0) }
        }
        let baseline = try probe(probes, parameters)
        progress?(.baseline(loss: baseline))
        var best = [MLXArray]()
        var bestLoss = Float.infinity
        var bestStep = 0
        let interval = max(1, config.steps / 10)

        for step in 1...config.steps {
            let report = try autoreleasepool { () throws -> ACEDiTTrainer.Progress in
                let item = try batch((step - 1) % trainingCount, rng: &rng)
                let objective = valueAndGrad({ (p: [MLXArray]) in [item.loss(model, p)] },
                                             argumentNumbers: Array(parameters.indices))
                let (values, gradients) = objective(parameters)
                let squared = gradients.reduce(MLXArray(Float(0))) { $0 + ($1 * $1).sum() }
                try checkedEval(values, squared)
                let loss = values[0].item(Float.self)
                let norm = squared.item(Float.self).squareRoot()
                guard loss.isFinite, norm.isFinite else { throw ACEDiTError("Non-finite gradient or training loss.") }
                try Task.checkCancellation()
                // Adam with bias correction and unit global norm clipping.
                let correction1 = 1 - pow(Float(0.9), Float(step))
                let correction2 = 1 - pow(Float(0.999), Float(step))
                for i in parameters.indices {
                    let g = gradients[i] / max(1, norm)
                    first[i] = 0.9 * first[i] + 0.1 * g
                    second[i] = 0.999 * second[i] + 0.001 * g * g
                    let update = (first[i] / correction1) / (sqrt(second[i] / correction2) + 1e-8)
                    parameters[i] = parameters[i] - config.learningRate * update
                }
                try checkedEval(parameters + first + second)
                var measured: Float?
                if step >= trainingCount && (step.isMultiple(of: interval) || step == config.steps) {
                    let score = try probe(probes, parameters)
                    measured = score
                    if score < bestLoss {
                        best = parameters
                        bestLoss = score
                        bestStep = step
                    }
                }
                return .step(completed: step, total: config.steps, loss: loss, probeLoss: measured)
            }
            progress?(report)
        }
        try Task.checkCancellation()
        var arrays = [String: MLXArray]()
        for (i, name) in ACEDiTTrainer.projections.enumerated() {
            let path = "model.transformer.layers.23.mlp.\(name)"
            arrays[path + ".lora_A.weight"] = best[2 * i]
            arrays[path + ".lora_B.weight"] = best[2 * i + 1]
        }
        let metadata = ACEDiTAdapter.exportMetadata(rank: config.rank, publication: publication)
        let bytes = try saveToData(arrays: arrays, metadata: metadata)
        let adapter = try ACEDiTAdapter(safetensors: bytes)
        return .init(safetensors: bytes, adapter: adapter, initialProbeLoss: baseline,
                     selectedProbeLoss: bestLoss, selectedStep: bestStep, usedValidationExamples: heldOut)
    }
}
