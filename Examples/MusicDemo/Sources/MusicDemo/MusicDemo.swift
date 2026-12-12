import AFMKitMusic
import AFMKitMusicMLX
import Darwin
import Foundation

@main
struct MusicDemo {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count == 4, let seconds = Double(args[3]) else {
            print("Usage: MusicDemo MODEL_DIRECTORY OUTPUT.wav SECONDS")
            exit(64)
        }
        do {
            let music = try NativeACEMusic(modelDirectory: URL(fileURLWithPath: args[1]))
            let wave = try await music.song(
                prompt: "Instrumental jazz trio, warm acoustic piano, upright bass and brushed drums.",
                duration: seconds, seed: 1966)
            try wave.write(to: URL(fileURLWithPath: args[2]), options: .withoutOverwriting)
            print("Rendered \(wave.count) bytes of stereo WAV.")
        } catch {
            print("MusicDemo failed: \(error.localizedDescription)")
            exit(1)
        }
    }
}
