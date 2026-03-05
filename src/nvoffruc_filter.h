#pragma once

#include <Windows.h>
#include <cuda.h>
#include <vector>
#include <memory>
#include <atomic>
#include <mutex>
#include "NvOFFRUC.h"

class NvOFFRUCFilter {
public:
    NvOFFRUCFilter();
    ~NvOFFRUCFilter();

    // Initialize the filter with frame dimensions and GPU ID
    bool init(int width, int height, int gpuId, NvOFFRUCSurfaceFormat format);

    // Process two YUV420P8 frames and generate interpolated output (NV12 path)
    bool processNV12(const uint8_t* srcY1, const uint8_t* srcU1, const uint8_t* srcV1,
                     const uint8_t* srcY2, const uint8_t* srcU2, const uint8_t* srcV2,
                     uint8_t* dstY, uint8_t* dstU, uint8_t* dstV,
                     int width, int height, int strideY, int strideUV,
                     double timestamp);

    // Process two RGBS frames and generate interpolated output (ARGB path)
    // Each plane is float32. stride is in bytes.
    bool processARGB(const uint8_t* srcR1, const uint8_t* srcG1, const uint8_t* srcB1,
                     const uint8_t* srcR2, const uint8_t* srcG2, const uint8_t* srcB2,
                     uint8_t* dstR, uint8_t* dstG, uint8_t* dstB,
                     int width, int height, int stride,
                     double timestamp);

    // Cleanup resources
    void destroy();

private:
    // DLL handle and function pointers
    HINSTANCE hDLL;
    PtrToFuncNvOFFRUCCreate NvOFFRUCCreate;
    PtrToFuncNvOFFRUCRegisterResource NvOFFRUCRegisterResource;
    PtrToFuncNvOFFRUCProcess NvOFFRUCProcess;
    PtrToFuncNvOFFRUCDestroy NvOFFRUCDestroy;

    // NvOFFRUC handle
    NvOFFRUCHandle hFRUC;

    // CUDA context and resources
    CUdevice cuDevice;
    CUcontext cuContext;
    std::vector<CUdeviceptr> resourcePool;
    std::vector<size_t> resourcePitches;
    std::mutex processMutex;  // Protect NvOFFRUC process calls

    // Frame dimensions
    int width;
    int height;
    NvOFFRUCSurfaceFormat surfaceFormat;

    // Helper methods
    bool loadDLL();
    bool initCUDA(int gpuId);
    bool allocateResources();
    bool registerResources();
};
