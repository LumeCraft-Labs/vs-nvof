#include "format_convert.h"
#include <cuda.h>
#include <vector>
#include <stdexcept>

void convertYUV420PtoNV12(const uint8_t* srcY, const uint8_t* srcU, const uint8_t* srcV,
                          CUdeviceptr dstNV12, int width, int height,
                          int strideY, int strideUV, size_t dstPitch) {
    // Copy Y plane directly using CUDA Driver API
    CUDA_MEMCPY2D copyY = {0};
    copyY.srcMemoryType = CU_MEMORYTYPE_HOST;
    copyY.srcHost = srcY;
    copyY.srcPitch = strideY;
    copyY.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copyY.dstDevice = dstNV12;
    copyY.dstPitch = dstPitch;
    copyY.WidthInBytes = width;
    copyY.Height = height;

    CUresult result = cuMemcpy2D(&copyY);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to copy Y plane: ") + errStr);
    }

    // Interleave U and V on CPU
    int uvWidth = width / 2;
    int uvHeight = height / 2;
    std::vector<uint8_t> uvInterleaved(uvWidth * uvHeight * 2);

    for (int y = 0; y < uvHeight; y++) {
        for (int x = 0; x < uvWidth; x++) {
            int srcIdx = y * strideUV + x;
            int dstIdx = y * uvWidth * 2 + x * 2;
            uvInterleaved[dstIdx] = srcU[srcIdx];      // U
            uvInterleaved[dstIdx + 1] = srcV[srcIdx];  // V
        }
    }

    // Copy interleaved UV plane to device
    CUDA_MEMCPY2D copyUV = {0};
    copyUV.srcMemoryType = CU_MEMORYTYPE_HOST;
    copyUV.srcHost = uvInterleaved.data();
    copyUV.srcPitch = uvWidth * 2;
    copyUV.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copyUV.dstDevice = dstNV12 + dstPitch * height;
    copyUV.dstPitch = dstPitch;
    copyUV.WidthInBytes = uvWidth * 2;
    copyUV.Height = uvHeight;

    result = cuMemcpy2D(&copyUV);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to copy UV plane: ") + errStr);
    }
}

void convertNV12toYUV420P(CUdeviceptr srcNV12, uint8_t* dstY, uint8_t* dstU, uint8_t* dstV,
                          int width, int height, size_t srcPitch,
                          int strideY, int strideUV) {
    // Copy Y plane directly using CUDA Driver API
    CUDA_MEMCPY2D copyY = {0};
    copyY.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copyY.srcDevice = srcNV12;
    copyY.srcPitch = srcPitch;
    copyY.dstMemoryType = CU_MEMORYTYPE_HOST;
    copyY.dstHost = dstY;
    copyY.dstPitch = strideY;
    copyY.WidthInBytes = width;
    copyY.Height = height;

    CUresult result = cuMemcpy2D(&copyY);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to copy Y plane: ") + errStr);
    }

    // Copy interleaved UV plane from device
    int uvWidth = width / 2;
    int uvHeight = height / 2;
    std::vector<uint8_t> uvInterleaved(uvWidth * uvHeight * 2);

    CUDA_MEMCPY2D copyUV = {0};
    copyUV.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copyUV.srcDevice = srcNV12 + srcPitch * height;
    copyUV.srcPitch = srcPitch;
    copyUV.dstMemoryType = CU_MEMORYTYPE_HOST;
    copyUV.dstHost = uvInterleaved.data();
    copyUV.dstPitch = uvWidth * 2;
    copyUV.WidthInBytes = uvWidth * 2;
    copyUV.Height = uvHeight;

    result = cuMemcpy2D(&copyUV);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to copy UV plane: ") + errStr);
    }

    // De-interleave UV on CPU
    for (int y = 0; y < uvHeight; y++) {
        for (int x = 0; x < uvWidth; x++) {
            int srcIdx = y * uvWidth * 2 + x * 2;
            int dstIdx = y * strideUV + x;
            dstU[dstIdx] = uvInterleaved[srcIdx];      // U
            dstV[dstIdx] = uvInterleaved[srcIdx + 1];  // V
        }
    }
}

void convertRGBStoARGB(const uint8_t* srcR, const uint8_t* srcG, const uint8_t* srcB,
                       CUdeviceptr dstARGB, int width, int height,
                       int stride, size_t dstPitch) {
    // Convert 3 float32 planes (R,G,B) to packed RGBA uint8.
    // NvOFFRUC "ARGBSurface" uses RGBA byte order (R,G,B,A = DXGI_FORMAT_R8G8B8A8_UNORM).
    // VapourSynth RGBS: 3 planes of float32 in [0.0, 1.0] range.
    int rowBytes = width * 4;
    std::vector<uint8_t> packed(rowBytes * height);

    const float* pR = reinterpret_cast<const float*>(srcR);
    const float* pG = reinterpret_cast<const float*>(srcG);
    const float* pB = reinterpret_cast<const float*>(srcB);
    int strideFloats = stride / sizeof(float);  // stride is in bytes, convert to float count

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int srcIdx = y * strideFloats + x;
            int dstIdx = y * rowBytes + x * 4;

            // Clamp to [0,1] and convert to uint8
            float r = pR[srcIdx];
            float g = pG[srcIdx];
            float b = pB[srcIdx];
            r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
            g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
            b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);

            packed[dstIdx + 0] = static_cast<uint8_t>(r * 255.0f + 0.5f);  // R
            packed[dstIdx + 1] = static_cast<uint8_t>(g * 255.0f + 0.5f);  // G
            packed[dstIdx + 2] = static_cast<uint8_t>(b * 255.0f + 0.5f);  // B
            packed[dstIdx + 3] = 255;                                       // A
        }
    }

    // Upload packed RGBA to device
    CUDA_MEMCPY2D copy = {0};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = packed.data();
    copy.srcPitch = rowBytes;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = dstARGB;
    copy.dstPitch = dstPitch;
    copy.WidthInBytes = rowBytes;
    copy.Height = height;

    CUresult result = cuMemcpy2D(&copy);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to upload RGBA data: ") + errStr);
    }
}

void convertARGBtoRGBS(CUdeviceptr srcARGB, uint8_t* dstR, uint8_t* dstG, uint8_t* dstB,
                       int width, int height, size_t srcPitch,
                       int stride) {
    // Download packed RGBA from device
    int rowBytes = width * 4;
    std::vector<uint8_t> packed(rowBytes * height);

    CUDA_MEMCPY2D copy = {0};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = srcARGB;
    copy.srcPitch = srcPitch;
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = packed.data();
    copy.dstPitch = rowBytes;
    copy.WidthInBytes = rowBytes;
    copy.Height = height;

    CUresult result = cuMemcpy2D(&copy);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to download RGBA data: ") + errStr);
    }

    // Convert packed RGBA uint8 to 3 float32 planes
    float* pR = reinterpret_cast<float*>(dstR);
    float* pG = reinterpret_cast<float*>(dstG);
    float* pB = reinterpret_cast<float*>(dstB);
    int strideFloats = stride / sizeof(float);

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int srcIdx = y * rowBytes + x * 4;
            int dstIdx = y * strideFloats + x;

            pR[dstIdx] = packed[srcIdx + 0] / 255.0f;  // R
            pG[dstIdx] = packed[srcIdx + 1] / 255.0f;  // G
            pB[dstIdx] = packed[srcIdx + 2] / 255.0f;  // B
        }
    }
}
