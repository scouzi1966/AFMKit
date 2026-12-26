import MLX

/// Keep a lossless transposed copy of the BF16 vocabulary matrix for
/// multi-row verification. One SIMD group accumulates 16 vocabulary logits
/// across up to four groups of eight tokens. Only the FP32 sum order changes.
struct V41TiledHead {
    let bank: MLXArray
    init(weight: MLXArray) {
        precondition(weight.dtype == .bfloat16 && weight.ndim == 2 && weight.dim(1) == 5120 && weight.dim(0).isMultiple(of: 64))
        bank = contiguous(weight.reshaped(-1,16,5120).transposed(0,2,1))
        bank.eval()
    }
    static let kernel = MLXFast.metalKernel(name:"afm_v41_tiled_head", inputNames:["x","w"], outputNames:["y"],source:"""
        uint t = thread_position_in_grid.x;
        uint tile = t / 32;
        uint lane = t % 32;
        uint r = ((lane / 4) & 4) + ((lane / 2) & 3);
        uint c = ((lane / 4) & 2) * 2 + (lane & 1) * 2;
        auto matrix = reinterpret_cast<const device bfloat2*>(w) + (tile * 5120 + r) * 8 + c / 2;
        auto input = reinterpret_cast<const device bfloat2*>(x) + c / 2;
        float2 acc[Rows][2] = {};
        for (uint k=0; k<5120; k+=8) {
            float2 b[2] = { float2(matrix[k * 8]), float2(matrix[k * 8 + 4]) };
            #pragma unroll
            for (uint m=0;m<Rows;++m) {
                float2 a = float2(input[(min(8*m+r,uint(Batch-1))*5120+k)/2]);
                #pragma unroll
                for (uint n=0;n<2;++n) {
                    metal::simdgroup_float8x8 left, right, add, out;
                    left.thread_elements()[0] = a.x;
                    left.thread_elements()[1] = a.y;
                    right.thread_elements()[0] = b[n].x;
                    right.thread_elements()[1] = b[n].y;
                    add.thread_elements()[0] = acc[m][n].x;
                    add.thread_elements()[1] = acc[m][n].y;
                    simdgroup_multiply_accumulate(out,left,right,add);
                    acc[m][n] = float2(out.thread_elements()[0],out.thread_elements()[1]);
                }
            }
        }
        for (uint m=0;m<Rows;++m) {
            if (8*m+r>=Batch) continue;
            for (uint n=0;n<2;++n) {
                uint off = (8*m+r)*N + 16*tile + n*8+c;
                y[off] = acc[m][n].x;
                y[off+1] = acc[m][n].y;
            }
        }
        """, header:"#include <metal_simdgroup_matrix>\n")

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let n = bank.dim(0)*16, m = x.dim(0)
        precondition((1...32).contains(m) && x.shape == [m, 5120] && x.dtype == .bfloat16)
        return Self.kernel([x,bank], template:[("N",n),("Batch",m),("Rows",(m+7)/8)],
            grid:(2*n,1,1),threadGroup:(128,1,1),outputShapes:[[1,m,n]],outputDTypes:[.float32],
            cacheConfiguration:true)[0]
    }
}
