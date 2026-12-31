import MLX

enum V41DecodeMetal {
    // Match MLX's FP8 vector reduction. Each lane consumes two packed
    // words and applies one E8M0 scale to the sum of eight products.
    private static let single = MLXFast.metalKernel(
        name: "afm_v41_single_fp8",
        inputNames: ["x", "w", "scales"], outputNames: ["y"],
        source: """
            constexpr uint Columns = 4;
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 31;
            uint channel = (tid / 32) * Columns;
            auto v = x + (channel / N) * K;
            auto matrix = reinterpret_cast<const device uint2*>(w) + channel * (K / 8);
            auto scale = scales + channel * (K / 32);
            float sum[Columns] = {};
            for (uint i = lane; i < K / 8; i += 32) {
                float inputs[8];
                #pragma unroll
                for (uint k = 0; k < 8; ++k) inputs[k] = float(v[i * 8 + k]);
                // Exponents are shared by 32 adjacent output channels.
                uint e = uint(scale[i / 4]);
                float s = as_type<float>(e == 0 ? 0x00400000u : e << 23);
                #pragma unroll
                for (uint j = 0; j < Columns; ++j) {
                    uint2 p = matrix[i + j * (K / 8)];
                    uint2 q = p >> 8;
                    half4 a = as_type<half4>(((p & 0x007f007fu) << 7) | ((p & 0x00800080u) << 8));
                    half4 b = as_type<half4>(((q & 0x007f007fu) << 7) | ((q & 0x00800080u) << 8));
                    float4 even = float4(a * half(256));
                    float4 odd = float4(b * half(256));
                    float partial = 0;
                    #pragma unroll
                    for (uint k = 0; k < 4; ++k) {
                        partial += inputs[2 * k] * even[k];
                        partial += inputs[2 * k + 1] * odd[k];
                    }
                    sum[j] += s * partial;
                }
            }
            #pragma unroll
            for (uint j = 0; j < Columns; ++j) {
                float total = simd_sum(sum[j]);
                if (lane == 0) y[channel + j] = bfloat(total);
            }
            """)

    /// The loader expands each 32-by-32 exponent tile across its rows.
    /// Four adjacent channels always share the same scale at this alignment.
    static func groupedOutput(_ x: MLXArray, weight: MLXArray, scale: MLXArray) -> MLXArray {
        precondition(x.shape == [1, 8, 4096] && x.dtype == .bfloat16)
        precondition(weight.shape == [8, 1024, 1024] && weight.dtype == .uint32)
        precondition(scale.shape == [8, 1024, 128] && scale.dtype == .uint8)
        return single([x, weight, scale], template: [("K", 4096), ("N", 1024)],
                      grid: (8 * 1024 * 32 / 4, 1, 1),
                      threadGroup: (128, 1, 1), outputShapes: [[1, 8, 1024]],
                      outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }

    /// Single-token dense banks in the 1214 loader share the same 32x32
    /// exponent tiles as the grouped output. K is a whole number of SIMD
    /// passes, so the fast MLX matvec uses eight inputs per lane.
    static func singleDense(_ x: MLXArray, weight: MLXArray, scale: MLXArray) -> MLXArray {
        let k = x.dim(-1), n = weight.dim(0)
        precondition(x.shape == [1, k] && x.dtype == .bfloat16 && k.isMultiple(of: 256))
        precondition(weight.shape == [n, k / 4] && weight.dtype == .uint32 && n.isMultiple(of: 32))
        precondition(scale.shape == [n, k / 32] && scale.dtype == .uint8)
        return single([x, weight, scale], template: [("K", k), ("N", n)],
                      grid: (n * 32 / 4, 1, 1), threadGroup: (128, 1, 1),
                      outputShapes: [[1, n]], outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
    }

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

    // Flash 1214 target, one token. Unlike the multi-token kernel below,
    // match the fast MXFP4 gather. A lane consumes sixteen inputs,
    // accumulating four groups of four products before scaling.
    private static let routed = MLXFast.metalKernel(
        name: "afm_v41_routed_pair",
        inputNames: ["x", "gate", "gs", "up", "us", "ids"], outputNames: ["y"],
        source: """
            const uint tid = thread_position_in_grid.x;
            const uint lane = tid & 31;
            const uint row = (tid / 32) * Columns;
            const uint route = row / N;
            const uint channel = row % N;
            const uint index = uint(ids[route]) * N + channel;
            auto v = reinterpret_cast<const device bfloat4*>(x);
            float sums[2][Columns] = {};
            for (uint i = lane; i < 320; i += 32) {
                float4 val[4];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) val[j] = float4(v[i * 4 + j]);
                #pragma unroll
                for (uint bank = 0; bank < 2; ++bank) {
                    auto w = reinterpret_cast<const device uint2*>(bank == 0 ? gate : up);
                    auto scales = bank == 0 ? gs : us;
                    #pragma unroll
                    for (uint col = 0; col < Columns; ++col) {
                        uint2 p = w[(index + col) * 320 + i];
                        uint e = uint(scales[(index + col) * 160 + i / 2]);
                        float scale = as_type<float>(e == 0 ? 0x00400000u : e << 23);
                        float4 products = 0;
                        #pragma unroll
                        for (uint k = 0; k < 4; ++k) {
                            uint2 q = p >> (4 * k);
                            uint2 h = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
                            float4 packed = float4(as_type<half4>(h) * half(16384));
                            products += float4(val[0][k], val[1][k], val[2][k], val[3][k]) * packed;
                        }
                        float partial = ((products.x + products.y) + products.z) + products.w;
                        sums[bank][col] += partial * scale;
                    }
                }
            }
            #pragma unroll
            for (uint bank = 0; bank < 2; ++bank) {
                #pragma unroll
                for (uint col = 0; col < Columns; ++col) {
                    float result = simd_sum(sums[bank][col]);
                    if (lane == 0) y[(route * 2 + bank) * N + channel + col] = bfloat(result);
                }
            }
            """)

    static func routedPair(_ x: MLXArray, ids: MLXArray, gate: MLXArray, gateScale: MLXArray,
                           up: MLXArray, upScale: MLXArray, narrow: Bool = false) -> MLXArray {
        // A narrower output tile reduces live accumulators per SIMD group.
        // The sixteen-input lane reduction is unchanged.
        let n = 2304, columns = narrow ? 2 : 4
        precondition(x.dtype == .bfloat16 && x.shape == [1, 1, 1, 5120])
        precondition(ids.shape == [1, 6] && ids.dtype == .uint32)
        precondition(gate.shape == [gate.dim(0), n, 640] && gate.shape == up.shape)
        precondition(gate.dtype == .uint32 && up.dtype == .uint32)
        precondition(gateScale.shape == [gate.dim(0), n, 160] && upScale.shape == gateScale.shape)
        precondition(gateScale.dtype == .uint8 && upScale.dtype == .uint8)
        return routed([x, gate, gateScale, up, upScale, ids],
                      template: [("N", n), ("Columns", columns)],
                      grid: (ids.size * n * 32 / columns, 1, 1), threadGroup: (128, 1, 1),
                      outputShapes: [[1, 6, 1, 2 * n]], outputDTypes: [.bfloat16],
                      cacheConfiguration: true)[0]
    }

    // Unlike the gate projection, the 2304-wide down bank uses MLX's
    // eight-input reduction. Each of the six routes has its own input.
    private static let down = MLXFast.metalKernel(
        name: "afm_v41_routed_down",
        inputNames: ["x", "w", "scales", "ids"], outputNames: ["y"],
        source: """
            const uint tid = thread_position_in_grid.x;
            const uint lane = tid & 31;
            const uint row = (tid / 32) * 4;
            const uint route = row / 5120;
            const uint base = uint(ids[route]) * 5120 + row % 5120;
            auto v = reinterpret_cast<const device bfloat4*>(x) + route * 576;
            float sums[4] = {};
            for (uint i = lane; i < 288; i += 32) {
                float4 a = float4(v[i * 2]);
                float4 b = float4(v[i * 2 + 1]);
                #pragma unroll
                for (uint col = 0; col < 4; ++col) {
                    uint p = w[(base + col) * 288 + i];
                    uint e = uint(scales[(base + col) * 72 + i / 4]);
                    float s = as_type<float>(e == 0 ? 0x00400000u : e << 23);
                    float2 acc = 0.0f;
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        uint q = p >> (4 * j);
                        uint h = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
                        acc += float2(a[j], b[j]) * float2(as_type<half2>(h) * half(16384));
                    }
                    sums[col] += (acc.x + acc.y) * s;
                }
            }
            #pragma unroll
            for (uint col = 0; col < 4; ++col) {
                float total = simd_sum(sums[col]);
                if (lane == 0) y[row + col] = bfloat(total);
            }
            """)

    static func routedDown(_ x: MLXArray, ids: MLXArray, weight: MLXArray, scale: MLXArray) -> MLXArray {
        precondition(x.shape == [1, 6, 1, 2304] && x.dtype == .bfloat16)
        precondition(ids.shape == [1, 6] && ids.dtype == .uint32)
        precondition(weight.shape == [weight.dim(0), 5120, 288] && weight.dtype == .uint32)
        precondition(scale.shape == [weight.dim(0), 5120, 72] && scale.dtype == .uint8)
        return down([x, weight, scale, ids], grid: (6 * 5120 * 32 / 4, 1, 1),
                    threadGroup: (128, 1, 1), outputShapes: [[1, 6, 1, 5120]],
                    outputDTypes: [.bfloat16], cacheConfiguration: true)[0]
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
