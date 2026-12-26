import MLX

/// Alternate lossless layout for the original DeepSeek E4M3 tensors.
/// A scale belongs to a 32x32 tile, so sixteen output columns always
/// share one exponent. Each SIMD group handles 16 channels across up to
/// 24 token rows, with one read of each packed matrix element.
struct V41DenseTile {
    let bank: MLXArray
    let scale: MLXArray
    let n: Int
    let g: Int
    init(weight: MLXArray, scale: MLXArray) {
        let k = weight.dim(-1)*4
        precondition(weight.dtype == .uint32 && scale.dtype == .uint8)
        precondition(weight.dim(-2).isMultiple(of: 64) && k.isMultiple(of: 32))
        precondition(scale.shape == Array(weight.shape.dropLast()) + [k/32])
        n = weight.dim(-2)
        g = weight.ndim == 3 ? weight.dim(0) : 1
        bank = contiguous(weight.view(dtype:.uint8).reshaped(-1,16,k).transposed(0,2,1)).view(dtype:.uint32)
        self.scale = contiguous(scale.reshaped(-1,32,k/32)[0...,0,0...])
        MLX.eval(bank,self.scale)
    }
    static let kernel = MLXFast.metalKernel(name:"afm_v41_tiled_dense", inputNames:["x","w","scales"],outputNames:["y"],source:"""
        uint t = thread_position_in_grid.x;
        uint tile = t / 32;
        uint group = tile / (N/16);
        uint lane = t % 32;
        uint r = ((lane / 4) & 4) + ((lane / 2) & 3);
        uint c = ((lane / 4) & 2) * 2 + (lane & 1) * 2;
        auto matrix = reinterpret_cast<const device ushort*>(w) + (tile * K + r) * 8 + c / 2;
        auto input = reinterpret_cast<const device bfloat2*>(x) + (group*K+c)/2;
        float2 acc[Rows][2] = {};
        for (uint k=0; k<K; k+=32) {
          uint e = scales[(tile/2)*(K/32)+k/32];
          float s = as_type<float>(max(0x400000u,e<<23)) * 256.f;
          #pragma unroll
          for (uint j=0;j<4;++j) {
            float2 b[2];
            #pragma unroll
            for (uint n=0;n<2;++n) {
                uint p = matrix[(k+j*8)*8+4*n];
                p = (p & 255u) | ((p & 65280u)<<8);
                b[n] = float2(as_type<half2>(((p&0x007f007fu)<<7)|((p&0x00800080u)<<8)))*s;
            }
            #pragma unroll
            for (uint m=0;m<Rows;++m) {
                float2 a = float2(input[(min(8*m+r,uint(Batch-1))*G*K+k+8*j)/2]);
                #pragma unroll
                for (uint n=0;n<2;++n) {
                    metal::simdgroup_float8x8 left,right,add,out;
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
        }
        for (uint m=0;m<Rows;++m) {
            if (8*m+r>=Batch) continue;
            for (uint n=0;n<2;++n) {
                uint off = (8*m+r)*N*G + 16*tile + n*8+c;
                y[off] = bfloat(acc[m][n].x);
                y[off+1] = bfloat(acc[m][n].y);
            }
        }
        """, header:"#include <metal_simdgroup_matrix>\n")

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let m = x.dim(0)
        precondition(x.dtype == .bfloat16 && (1...24).contains(m) && x.dim(-1) == bank.dim(1))
        precondition(x.size == m * g * x.dim(-1))
        return Self.kernel([x,bank,scale], template:[("N",n),("G",g),("K",x.dim(-1)),("Batch",m),("Rows",(m+7)/8)],
            grid:(2*n*g,1,1),threadGroup:(128,1,1),outputShapes:[Array(x.shape.dropLast())+[n]],outputDTypes:[.bfloat16],
            cacheConfiguration:true)[0]
    }
}
