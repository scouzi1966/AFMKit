import AFMKitMusicMLX
import Darwin
import Foundation

/// An offline example. Only the final adapter is written to disk.
@main
struct TrainSoundAdapter {
    struct Job: Decodable {
        let name: String
        let creator: String?
        let steps, rank, excerptFrames: Int?
        let learningRate: Float?
        let seed: UInt64?
        let training: [Take]
        let validation: [Take]?
    }

    struct Take: Decodable {
        let prompt: String
        let lyrics: String?
        let seconds: Double
        let seed: UInt64
    }

    static func main() async {
        let args = CommandLine.arguments
        guard args.count == 4 || (args.count == 6 && args[4] == "--package") else {
            print("Usage: TrainSoundAdapter MODEL_DIRECTORY JOB.json OUTPUT.safetensors")
            print("   or: TrainSoundAdapter MODEL_DIRECTORY JOB.json OUTPUT_FOLDER --package LICENSE")
            print("ACE Music https://acemusic.ai")
            print("Agreement \(ACEFlashAgreement.source)")
            exit(args.dropFirst().first == "--help" ? 0 : 64)
        }
        do {
            let root = URL(fileURLWithPath: args[1])
            let output = URL(fileURLWithPath: args[3])
            let job = try JSONDecoder().decode(Job.self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
            let details = try ACEDiTAdapter.Publication(name: job.name, creator: job.creator)
            let agreement = try args.count == 6 ? ACEFlashAgreement(Data(contentsOf: URL(fileURLWithPath: args[5]))) : nil
            var config = ACEDiTTrainer.Configuration()
            config.steps = job.steps ?? config.steps
            config.rank = job.rank ?? config.rank
            config.learningRate = job.learningRate ?? config.learningRate
            config.excerptFrames = job.excerptFrames ?? config.excerptFrames
            config.seed = job.seed ?? config.seed
            try config.validate()
            let takes = job.training + (job.validation ?? [])
            guard (1...64).contains(job.training.count), (job.validation?.count ?? 0) <= 8,
                  config.steps >= job.training.count,
                  takes.allSatisfy({ (1...600).contains($0.seconds) && !$0.prompt.isEmpty }),
                  (agreement == nil) == (output.pathExtension.lowercased() == "safetensors"),
                  output.lastPathComponent.lowercased() != "adapter_model.safetensors",
                  !FileManager.default.fileExists(atPath: output.path) else {
                print("Check the job and choose an unused .safetensors file, or a new folder with --package.")
                exit(64)
            }

            let bits = ProcessInfo.processInfo.environment["AFMKIT_MUSIC_BITS"] ?? "4"
            guard let precision = Int(bits) else { throw NativeACEMusic.Failure.invalid }
            var settings = ACEGenerationSettings()
            settings.fixedDuration = true
            let engine = try NativeACEMusic(modelDirectory: root, bits: precision, settings: settings, memoryPolicy: .staged)
            var examples = [ACEDiTTrainingExample]()
            for (index, take) in takes.enumerated() {
                print("Preparing take \(index + 1) of \(takes.count)")
                let performance = try await engine.performance(prompt: take.prompt, lyrics: take.lyrics ?? "",
                      duration: take.seconds, seed: take.seed, retainForRetake: false, retainForTraining: true)
                examples.append(try performance.trainingExample())
            }
            await engine.unload()
            let result = try await ACEDiTTrainer().train(
                modelDirectory: root, examples: Array(examples.prefix(job.training.count)),
                validation: Array(examples.dropFirst(job.training.count)), configuration: config, publication: details
            ) { progress in
                switch progress {
                case .preparing: break
                case let .baseline(loss): print("Initial probe loss \(loss)")
                case let .step(step, total, loss, probe):
                    if let probe { print("Step \(step)/\(total)  Training loss \(loss)  Probe loss \(probe)") }
                }
            }
            if let agreement {
                try result.writeDistribution(to: output, agreement: agreement)
            } else {
                try result.write(to: output)
            }
            let label = result.usedValidationExamples ? "Validation" : "Training"
            print("\(label) probe \(result.initialProbeLoss) → \(result.selectedProbeLoss) at step \(result.selectedStep)")
            if !result.improved { print("The selected adapter did not improve on the base model. Review before sharing.") }
            print("Saved \(result.safetensors.count) bytes to \(output.path)")
            print("SHA-256 \(result.adapter.fingerprint)")
        } catch {
            print("TrainSoundAdapter failed: \(error.localizedDescription)")
            exit(1)
        }
    }
}
