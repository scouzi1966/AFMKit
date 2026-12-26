import MLX

enum V41DecodeMetal {
    // One SIMD group reuses each packed E4M3 word across verification
    // tokens. Grouped attention projections read the original token-major
    // layout without a pair of transposes.
    private static let dense = MLXFast.metalKernel(
        name: "afm_v41_multi",
        inputNames: ["x", "w", "scales"], outputNames: ["y"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 31;
            uint channel = tid / 32 * Columns;
            uint group = channel / N;
            auto v = reinterpret_cast<const device bfloat4*>(x) + group * (K / 4);
            auto matrix = w + channel * (K / 4);
            auto scale = scales + channel * (K / 32);
            float sum[Columns][Batch] = {};
            for (uint i = lane; i < K / 4; i += 32) {
                float4 inputs[Batch];
                #pragma unroll
                for (uint j = 0; j < Batch; ++j)
                    inputs[j] = float4(v[j * Groups * (K / 4) + i]);
                uint e = uint(scale[i / 8]);
                float s = as_type<float>(e == 0 ? 0x00400000u : e << 23);
                #pragma unroll
                for (uint j = 0; j < Columns; ++j) {
                    uint p = matrix[i + j * (K / 4)];
                    uint q = p >> 8;
                    // Unpack the even and odd E4M3 bytes as signed half2,
                    // then correct the exponent bias before the E8M0 scale.
                    half2 a = as_type<half2>(((p & 0x007f007fu) << 7) | ((p & 0x00800080u) << 8));
                    half2 b = as_type<half2>(((q & 0x007f007fu) << 7) | ((q & 0x00800080u) << 8));
                    float4 values = float4(half4(a.x, b.x, a.y, b.y) * half(256));
                    #pragma unroll
                    for (uint m = 0; m < Batch; ++m)
                        sum[j][m] += dot(values, inputs[m]) * s;
                }
            }
            #pragma unroll
            for (uint c = 0; c < Columns; ++c) {
                #pragma unroll
                for (uint j = 0; j < Batch; ++j) {
                    float total = simd_sum(sum[c][j]);
                    if (lane == 0) y[j * Groups * N + channel + c] = bfloat(total);
                }
            }
            """)

    static func project(_ x: MLXArray, weight: MLXArray, scale: MLXArray, columns: Int = 1) -> MLXArray {
        let k = x.dim(-1), n = weight.dim(-2), groups = weight.ndim == 3 ? weight.dim(0) : 1
        // The checkpoint stores one exponent per 32x32 tile. A vector
        // cannot straddle that tile, even at a boundary between groups.
        precondition([1, 2, 4].contains(columns) && n.isMultiple(of: columns * 4))
        precondition(x.dtype == .bfloat16 && k.isMultiple(of: 32))
        precondition(weight.dtype == .uint32 && weight.dim(-1) == k / 4)
        precondition(scale.dtype == .uint8 && scale.shape == Array(weight.shape.dropLast()) + [k / 32])
        precondition(x.shape == (weight.ndim == 3 ? [x.dim(0), groups, k] : [x.dim(0), k]))
        return dense([x, weight, scale],
                     template: [("K", k), ("N", n), ("Groups", groups), ("Batch", x.dim(0)), ("Columns", columns)],
                     grid: (groups * n * 32 / columns, 1, 1), threadGroup: (128, 1, 1),
                     outputShapes: [Array(x.shape.dropLast()) + [n]], outputDTypes: [.bfloat16],
                     cacheConfiguration: true)[0]
    }

    // Gate and up are separate checkpoint banks. Compute their output
    // channels together so each route reads a single activation vector.
    private static let paired = MLXFast.metalKernel(
        name: "afm_v41_expert_pair",
        inputNames: ["x", "gate", "gs", "up", "us", "ids"], outputNames: ["y"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 31;
            uint route = tid / (N * 32);
            uint channel = (tid / 32) % N;
            uint index = uint(ids[route]) * N + channel;
            auto v = reinterpret_cast<const device bfloat4*>(x) + (route / Routes) * (K / 4);
            float sum[2] = {};
            for (uint i = lane; i < K / 8; i += 32) {
                float4 a = float4(v[i * 2]);
                float4 b = float4(v[i * 2 + 1]);
                #pragma unroll
                for (uint bank = 0; bank < 2; ++bank) {
                    uint p = (bank == 0 ? gate : up)[index * (K / 8) + i];
                    uint e = uint((bank == 0 ? gs : us)[index * (K / 32) + i / 4]);
                    float s = as_type<float>(e == 0 ? 0x00400000u : e << 23);
                    // Expand paired E2M1 nibbles into the corresponding
                    // signed half subnormals, then restore their bias.
                    float2 acc = 0.0f;
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        uint q = p >> (4 * j);
                        uint h = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
                        acc += float2(a[j], b[j]) * float2(as_type<half2>(h) * half(16384));
                    }
                    sum[bank] += (acc.x + acc.y) * s;
                }
            }
            #pragma unroll
            for (uint bank = 0; bank < 2; ++bank) {
                float total = simd_sum(sum[bank]);
                if (lane == 0) y[(route * 2 + bank) * N + channel] = bfloat(total);
            }
            """)

    static func gateUp(_ x: MLXArray, ids: MLXArray, gate: MLXArray, gateScale: MLXArray,
                       up: MLXArray, upScale: MLXArray) -> MLXArray {
        let k = x.dim(-1), n = gate.dim(1)
        precondition(x.dtype == .bfloat16 && x.shape == [ids.dim(0), 1, 1, k] && k.isMultiple(of: 32))
        precondition(ids.ndim == 2 && gate.ndim == 3 && gate.dim(2) == k / 8 && gate.shape == up.shape)
        precondition(gate.dtype == .uint32 && up.dtype == .uint32)
        precondition(gateScale.shape == [gate.dim(0), n, k / 32] && upScale.shape == gateScale.shape)
        precondition(gateScale.dtype == .uint8 && upScale.dtype == .uint8)
        return paired([x, gate, gateScale, up, upScale, ids],
                      template: [("K", k), ("N", n), ("Routes", ids.dim(1))],
                      grid: (ids.size * n * 32, 1, 1), threadGroup: (128, 1, 1),
                      outputShapes: [ids.shape + [1, 2 * n]], outputDTypes: [.bfloat16],
                      cacheConfiguration: true)[0]
    }
}
