/**
 * \file
 * \brief primTransfDiv kernel implementation
 */

#include "prim_transf_kernel.h"
#include "transfer_param_struct_div3.cuh"
#include "common.cuh"
#include "Macro.cuh"

__device__ inline float sample3DLinearBorderPrim(
    const float* vol,
    vec3i dims,
    float x,
    float y,
    float z
) {
    if (!vol) return 0.0f;

    const float fx = x - HALF;
    const float fy = y - HALF;
    const float fz = z - HALF;
    const int x0 = static_cast<int>(floorf(fx));
    const int y0 = static_cast<int>(floorf(fy));
    const int z0 = static_cast<int>(floorf(fz));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const int z1 = z0 + 1;
    const float tx = fx - float(x0);
    const float ty = fy - float(y0);
    const float tz = fz - float(z0);

    auto at = [&](int xi, int yi, int zi) -> float {
        if (xi < 0 || yi < 0 || zi < 0 || xi >= dims.x || yi >= dims.y || zi >= dims.z) return 0.0f;
        return vol[(static_cast<size_t>(zi) * dims.y + yi) * dims.x + xi];
    };

    const float c000 = at(x0, y0, z0);
    const float c100 = at(x1, y0, z0);
    const float c010 = at(x0, y1, z0);
    const float c110 = at(x1, y1, z0);
    const float c001 = at(x0, y0, z1);
    const float c101 = at(x1, y0, z1);
    const float c011 = at(x0, y1, z1);
    const float c111 = at(x1, y1, z1);

    const float c00 = c000 + (c100 - c000) * tx;
    const float c10 = c010 + (c110 - c010) * tx;
    const float c01 = c001 + (c101 - c001) * tx;
    const float c11 = c011 + (c111 - c011) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

__global__ void primTransfDiv(
    float* const result,
    TransferParamStructDiv3 params,
    const vec3i startIdx,
    const int maxZ,
    const vec3i doseDims,
    cudaTextureObject_t bevPrimDoseTex,
    const float* bevPrimDoseData,
    const vec3i bevPrimDoseDims
) {
    unsigned int x = startIdx.x + blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int y = startIdx.y + blockDim.y * blockIdx.y + threadIdx.y;

    if (x < doseDims.x && y < doseDims.y) {
        params.init(x, y); // Initialize object with current index position
        const int sliceStride = doseDims.x * doseDims.y;
        float* res = result + startIdx.z * sliceStride + y * doseDims.x + x;
        
        for (int z = startIdx.z; z <= maxZ; ++z) {
            vec3f pos = params.getFanIdx(z) + make_vec3f(HALF, HALF, HALF); // Compensate for voxel value sitting at centre of voxel
            
            // Check bounds
            if (pos.x < 0.0f || pos.y < 0.0f || pos.z < 0.0f) {
            res += sliceStride;
            continue;
            }
            
            float tmp = (bevPrimDoseTex != 0)
                ? tex3D<float>(bevPrimDoseTex, pos.x, pos.y, pos.z)
                : sample3DLinearBorderPrim(bevPrimDoseData, bevPrimDoseDims, pos.x, pos.y, pos.z);
            
            if (tmp > 0.0f) { // Only write to global memory if non-zero
                *res += tmp;
            }
            res += sliceStride;
        }
    }
}

__global__ void nucTransfDiv(
    float* const result,
    TransferParamStructDiv3 params,
    const vec3i startIdx,
    const int maxZ,
    const vec3i doseDims,
    cudaTextureObject_t bevNucDoseTex,
    const float* bevNucDoseData,
    const vec3i bevNucDoseDims
) {
    unsigned int x = startIdx.x + blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int y = startIdx.y + blockDim.y * blockIdx.y + threadIdx.y;

    if (x < doseDims.x && y < doseDims.y) {
        params.init(x, y);
        const int sliceStride = doseDims.x * doseDims.y;
        float* res = result + startIdx.z * sliceStride + y * doseDims.x + x;

        for (int z = startIdx.z; z <= maxZ; ++z) {
            vec3f pos = params.getFanIdx(z) + make_vec3f(HALF, HALF, HALF);

            if (pos.x < 0.0f || pos.y < 0.0f || pos.z < 0.0f) {
                res += sliceStride;
                continue;
            }

            float tmp = (bevNucDoseTex != 0)
                ? tex3D<float>(bevNucDoseTex, pos.x, pos.y, pos.z)
                : sample3DLinearBorderPrim(bevNucDoseData, bevNucDoseDims, pos.x, pos.y, pos.z);

            if (tmp > 0.0f) {
                *res += tmp;
            }
            res += sliceStride;
        }
    }
}
