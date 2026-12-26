import MLX

/// Integrate the accept/reject draws from Block Verification (ICLR 2025,
/// https://arxiv.org/abs/2403.10444, Alg. 2) into the existing categorical
/// sampler. Only used with unfiltered temperature-one target sampling.
/// A proposal may depend on earlier IDs. Its depth decision must never look
/// ahead at the token being tested or any of the later proposed IDs.
enum V41BlockVerification {
    // One thread for the whole path (at most five proposals). Each p and q
    // contains the distribution conditional on the *preceding* draft tokens.
    private static let prefix = MLXFast.metalKernel(
        name: "afm_v41_block_prefix", inputNames: ["p", "q", "ids"], outputNames: ["alpha"],
        source: """
            float a = 1.0f;
            alpha[0] = a;
            for (uint i = 0; i < Count; ++i) {
                uint j = i * Width + ids[i];
                a = min(1.0f, (a * p[j]) / max(q[j], 1.17549435e-38f));
                alpha[i+1] = a;
            }
            """)

    // B_i is the probability the longest accepted prefix reaches i, given
    // the proposed path. The i-th row has unnormalized mass B_(i+1) on the
    // proposal and B_i - B_(i+1) on the normalized residual. The sampler's
    // normalization divides by B_i. For a zero residual and alpha=1 the draft
    // is necessarily accepted. Unreachable rows use the target distribution.
    private static let backward = MLXFast.metalKernel(
        name: "afm_v41_block_backward",
        inputNames: ["alpha", "mass"], outputNames: ["coeff"],
        source: """
            float b = alpha[Count];
            for (int i = Count-1; i >= 0; --i) {
                float d = (1.0f - alpha[i]) + mass[i];
                float residual = d > 0.0f ? (1.0f - b) / d : 0.0f;
                coeff[i*3] = b;
                coeff[i*3+1] = residual;
                b = min(1.0f, b + residual * mass[i]);
                coeff[i*3+2] = b;
            }
            """)

    private static let mix = MLXFast.metalKernel(
        name: "afm_v41_block_logits",
        inputNames: ["p", "rem", "ids", "coeff"], outputNames: ["out"],
        source: """
            uint j = thread_position_in_grid.x;
            uint row = j / Width;
            float value = (j % Width == ids[row] ? coeff[3*row] : 0.0f)
                + coeff[3*row+1] * rem[j];
            if (coeff[3*row+2] <= 0.0f) value = p[j];
            out[j] = value > 0.0f ? metal::log(value) : -INFINITY;
            """)

    static func apply(target p: MLXArray, draft q: MLXArray, tokens: [Int]) -> MLXArray {
        let count = tokens.count, width = p.dim(-1)
        precondition((1...5).contains(count) && p.shape == [count, width] && p.shape == q.shape)
        precondition(p.dtype == .float32 && q.dtype == .float32)
        precondition(tokens.allSatisfy { (0..<width).contains($0) })
        let ids = MLXArray(tokens.map(UInt32.init))
        let alpha = prefix([p, q, ids], template: [("Count", count), ("Width", width)],
            grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[count + 1]], outputDTypes: [.float32], cacheConfiguration: true)[0]
        let remainder = maximum(alpha[..<count].reshaped(count, 1) * p - q, 0)
        let mass = remainder.sum(axis: -1)
        let coeff = backward([alpha, mass], template: [("Count", count)],
            grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[count, 3]], outputDTypes: [.float32], cacheConfiguration: true)[0]
        return mix([p, remainder, ids, coeff], template: [("Width", width)],
            grid: (p.size, 1, 1), threadGroup: (min(256, p.size), 1, 1),
            outputShapes: [p.shape], outputDTypes: [.float32], cacheConfiguration: true)[0]
    }
}

/// Inverse CDF for a single draft vector. Sum consecutive groups of 256
/// on the GPU, then scan only the group containing the uniform sample.
enum V41DraftCDF {
    private static let choose = MLXFast.metalKernel(
        name: "afm_v41_draft_cdf",
        inputNames: ["q", "groups", "u"], outputNames: ["ids"],
        source: """
            uint lane = thread_position_in_grid.x;
            float masses[16];
            float local = 0;
            #pragma unroll
            for (uint j = 0; j < 16; ++j) {
                uint g = lane * 16 + j;
                masses[j] = g < 505 ? groups[g] : 0.f;
                local += masses[j];
            }
            float base = simd_prefix_exclusive_sum(local);
            float total = simd_sum(local);
            float draw = min(u[0] * total, as_type<float>(as_type<uint>(total) - 1u));
            uint owner = simd_max(local > 0.f && base <= draw ? lane : 0u);
            uint group = 0;
            float pos = base;
            for (uint j = 0; j < 16; ++j) {
                if (masses[j] > 0.f && pos <= draw) {
                    group = lane * 16 + j;
                    base = pos;
                }
                pos += masses[j];
            }
            group = simd_broadcast(group, ushort(owner));
            float value = max(0.f, draw - simd_broadcast(base, ushort(owner)));
            uint start = group * 256 + lane * 8;
            auto p = reinterpret_cast<const device float4*>(q + start);
            float4 a = p[0], b = p[1];
            local = dot(a + b, float4(1.f));
            pos = simd_prefix_exclusive_sum(local);
            uint token = 0;
            for (uint j = 0; j < 8; ++j) {
                float mass = j < 4 ? a[j] : b[j-4];
                if (mass > 0.f && pos <= value) token = start + j;
                pos += mass;
            }
            uint result = simd_max(token);
            if (lane == 0) ids[0] = result;
            """)

    static func sample(_ q: MLXArray, uniform: MLXArray) -> MLXArray {
        precondition(q.size == 129280 && q.dtype == .float32)
        precondition(uniform.size == 1 && uniform.dtype == .float32)
        let groups = q.reshaped(505, 256).sum(axis: 1)
        return choose([q, groups, uniform], grid: (32, 1, 1), threadGroup: (32, 1, 1),
                      outputShapes: [[1]], outputDTypes: [.uint32], cacheConfiguration: true)[0]
    }
}
