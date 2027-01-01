# ACE Music V1 Flash 0.4.4 on Apple silicon

This Swift implementation adapts the [v0.4.4 source](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bfce8631e4bb70566bf9a6b9f28dfa998af9cfde) for existing Flash weights. A consumer can use the score transforms without loading MLX.

## Working with ABC scores

- `ACEFlashScore.instrumental(_:)` removes word lines and renames declared vocal voices and their inline references. Keep a copy for Undo. Omit separately supplied lyrics when rendering the instrumental score. This does not remove a vocalist from recorded audio.
- `ACEFlashScore.withTempo(_:in:)` accepts a target quarter-note tempo. For a score with a numeric tempo header it scales subsequent numeric tempo cues in proportion. With no tempo header it inserts one before the key. Invalid targets and ambiguous headers return nil. Validate the result before replacing the draft.

## Decoder

The offline single-window FP16 path on Apple M4 Pro uses a 108-frame hop for 128-frame chunks with a nominal overlap of 32. It trims interior work after the third upsampling block and restores the time grid before inverse STFT. Streaming requests, retakes and coalesced 224-frame chunks retain their existing grid. No global MLX setting changes.

For a machine check, set `JAMDIAL_TEST_ACE_MODEL` to the local Flash snapshot directory containing `decoder/` and run `RadioOptimizationTests.testFlash044M4ProDecoderMatchesOriginalSamples` with Metal available. It compares every PCM byte for 128, 345 and 960 latent frames, including the end-aligned window. Timing measures decoding alone. The test skips without the local files or required Mac. Run `ACEFlashScoreTests` for the text transformations.

The [upstream desktop release](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.4.4) also ships separate tools for audio references, video editing and non-Apple backends. This module does not bundle them.
