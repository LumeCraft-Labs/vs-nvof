#include "nvoffruc_filter.h"
#include "format_convert.h"
#include <stdexcept>
#include <string>

NvOFFRUCFilter::NvOFFRUCFilter()
    : hDLL(nullptr)
    , NvOFFRUCCreate(nullptr)
    , NvOFFRUCRegisterResource(nullptr)
    , NvOFFRUCProcess(nullptr)
    , NvOFFRUCDestroy(nullptr)
    , hFRUC(nullptr)
    , cuDevice(0)
    , cuContext(nullptr)
    , width(0)
    , height(0)
    , surfaceFormat(NV12Surface) {
}

NvOFFRUCFilter::~NvOFFRUCFilter() {
    destroy();
}

bool NvOFFRUCFilter::loadDLL() {
    hDLL = LoadLibraryW(L"NvOFFRUC.dll");
    if (!hDLL) {
        throw std::runtime_error("Failed to load NvOFFRUC.dll. Ensure it's in PATH or plugin directory.");
    }

    NvOFFRUCCreate = (PtrToFuncNvOFFRUCCreate)GetProcAddress(hDLL, "NvOFFRUCCreate");
    NvOFFRUCRegisterResource = (PtrToFuncNvOFFRUCRegisterResource)GetProcAddress(hDLL, "NvOFFRUCRegisterResource");
    NvOFFRUCProcess = (PtrToFuncNvOFFRUCProcess)GetProcAddress(hDLL, "NvOFFRUCProcess");
    NvOFFRUCDestroy = (PtrToFuncNvOFFRUCDestroy)GetProcAddress(hDLL, "NvOFFRUCDestroy");

    if (!NvOFFRUCCreate || !NvOFFRUCRegisterResource || !NvOFFRUCProcess || !NvOFFRUCDestroy) {
        FreeLibrary(hDLL);
        hDLL = nullptr;
        throw std::runtime_error("Failed to load NvOFFRUC function pointers.");
    }

    return true;
}

bool NvOFFRUCFilter::initCUDA(int gpuId) {
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("CUDA initialization failed: ") + errStr);
    }

    int deviceCount = 0;
    result = cuDeviceGetCount(&deviceCount);
    if (result != CUDA_SUCCESS || gpuId >= deviceCount) {
        throw std::runtime_error("Invalid GPU ID or no CUDA devices available.");
    }

    result = cuDeviceGet(&cuDevice, gpuId);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to get CUDA device: ") + errStr);
    }

    // Use primary context instead of cuCtxCreate for CUDA 13.1+ compatibility
    result = cuDevicePrimaryCtxRetain(&cuContext, cuDevice);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        throw std::runtime_error(std::string("Failed to retain CUDA primary context: ") + errStr);
    }

    // Set the context as current for this thread
    result = cuCtxSetCurrent(cuContext);
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        cuDevicePrimaryCtxRelease(cuDevice);
        throw std::runtime_error(std::string("Failed to set CUDA context as current: ") + errStr);
    }

    return true;
}

bool NvOFFRUCFilter::allocateResources() {
    const int NUM_RESOURCES = 3;  // 2 input + 1 output
    resourcePool.resize(NUM_RESOURCES);
    resourcePitches.resize(NUM_RESOURCES);

    // Ensure context is set for current thread (may be called from different thread)
    CUresult ctxResult = cuCtxSetCurrent(cuContext);
    if (ctxResult != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(ctxResult, &errStr);
        throw std::runtime_error(std::string("Failed to set CUDA context in allocateResources: ") + errStr);
    }

    // Allocate based on surface format
    size_t pitch;
    size_t heightAlloc;
    if (surfaceFormat == NV12Surface) {
        pitch = static_cast<size_t>(width);
        heightAlloc = height + height / 2;  // NV12: Y + UV
    } else {
        // ARGB: 4 bytes per pixel, height rows
        pitch = static_cast<size_t>(width) * 4;
        heightAlloc = height;
    }
    size_t allocSize = pitch * heightAlloc;

    for (int i = 0; i < NUM_RESOURCES; i++) {
        CUdeviceptr devPtr;

        CUresult result = cuMemAlloc(&devPtr, allocSize);
        if (result != CUDA_SUCCESS) {
            const char* errStr;
            cuGetErrorString(result, &errStr);
            throw std::runtime_error(std::string("Failed to allocate CUDA memory: ") + errStr);
        }

        // Zero-initialize to avoid garbage in unwritten regions
        cuMemsetD8(devPtr, 0, allocSize);

        resourcePool[i] = devPtr;
        resourcePitches[i] = pitch;
    }

    return true;
}

bool NvOFFRUCFilter::registerResources() {
    NvOFFRUC_REGISTER_RESOURCE_PARAM regParam = {0};

    for (size_t i = 0; i < resourcePool.size(); i++) {
        regParam.pArrResource[i] = (void*)&resourcePool[i];
    }
    regParam.uiCount = static_cast<uint32_t>(resourcePool.size());
    regParam.pD3D11FenceObj = nullptr;  // NULL for CUDA (no fence needed)

    NvOFFRUC_STATUS status = NvOFFRUCRegisterResource(hFRUC, &regParam);
    if (status != NvOFFRUC_SUCCESS) {
        throw std::runtime_error(std::string("NvOFFRUCRegisterResource failed: ") +
                                 NvOFFRUCErrorString[status]);
    }

    return true;
}

bool NvOFFRUCFilter::init(int w, int h, int gpuId, NvOFFRUCSurfaceFormat format) {
    width = w;
    height = h;
    surfaceFormat = format;

    // Load DLL
    if (!loadDLL()) {
        return false;
    }

    // Initialize CUDA
    if (!initCUDA(gpuId)) {
        return false;
    }

    // Create NvOFFRUC instance (BEFORE allocating resources)
    NvOFFRUC_CREATE_PARAM createParams = {0};
    createParams.uiWidth = width;
    createParams.uiHeight = height;
    createParams.pDevice = nullptr;  // NULL for CUDA resources (confirmed from SDK sample)
    createParams.eResourceType = CudaResource;
    createParams.eSurfaceFormat = surfaceFormat;
    createParams.eCUDAResourceType = CudaResourceCuDevicePtr;

    NvOFFRUC_STATUS status = NvOFFRUCCreate(&createParams, &hFRUC);
    if (status != NvOFFRUC_SUCCESS) {
        char errorMsg[512];
        snprintf(errorMsg, sizeof(errorMsg),
                 "NvOFFRUCCreate failed with status code %d. "
                 "Width=%d, Height=%d, Format=%s, ResourceType=CUDA. "
                 "Possible causes: GPU doesn't support Optical Flow (Turing+ required), "
                 "invalid parameters, or insufficient GPU memory.",
                 status, width, height,
                 (surfaceFormat == NV12Surface) ? "NV12" : "ARGB");
        throw std::runtime_error(errorMsg);
    }

    // Allocate resources (AFTER creating NvOFFRUC instance)
    if (!allocateResources()) {
        return false;
    }

    // Register resources
    if (!registerResources()) {
        return false;
    }

    return true;
}

bool NvOFFRUCFilter::processNV12(const uint8_t* srcY1, const uint8_t* srcU1, const uint8_t* srcV1,
                              const uint8_t* srcY2, const uint8_t* srcU2, const uint8_t* srcV2,
                              uint8_t* dstY, uint8_t* dstU, uint8_t* dstV,
                              int w, int h, int strideY, int strideUV,
                              double timestamp) {
    // Ensure context is set for current thread (VapourSynth may call from different threads)
    CUresult ctxResult = cuCtxSetCurrent(cuContext);
    if (ctxResult != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(ctxResult, &errStr);
        throw std::runtime_error(std::string("Failed to set CUDA context in process: ") + errStr);
    }

    // Serialize all NvOFFRUC operations (SDK is stateful and not thread-safe)
    std::lock_guard<std::mutex> lock(processMutex);

    // Fixed resource indices: 0 = frame N, 1 = frame N+1, 2 = output
    const int RES_INPUT1 = 0;
    const int RES_INPUT2 = 1;
    const int RES_OUTPUT = 2;

    // Step 1: Upload frame N and feed to NvOFFRUC (bSkipWarp=0, matching SDK sample).
    // SDK stores this frame as reference. Output of this call is discarded.
    convertYUV420PtoNV12(srcY1, srcU1, srcV1, resourcePool[RES_INPUT1],
                         w, h, strideY, strideUV, resourcePitches[RES_INPUT1]);
    {
        NvOFFRUC_PROCESS_IN_PARAMS inParams = {0};
        NvOFFRUC_PROCESS_OUT_PARAMS outParams = {0};

        inParams.stFrameDataInput.pFrame = (void*)&resourcePool[RES_INPUT1];
        inParams.stFrameDataInput.nTimeStamp = 0.0;
        inParams.stFrameDataInput.nCuSurfacePitch = resourcePitches[RES_INPUT1];
        // bSkipWarp = 0 (default from {0} init) — SDK sample never uses bSkipWarp=1

        bool frameRepetition = false;
        outParams.stFrameDataOutput.pFrame = (void*)&resourcePool[RES_OUTPUT];
        outParams.stFrameDataOutput.nTimeStamp = 0.0;
        outParams.stFrameDataOutput.nCuSurfacePitch = resourcePitches[RES_OUTPUT];
        outParams.stFrameDataOutput.bHasFrameRepetitionOccurred = &frameRepetition;

        NvOFFRUC_STATUS status = NvOFFRUCProcess(hFRUC, &inParams, &outParams);
        if (status != NvOFFRUC_SUCCESS) {
            throw std::runtime_error(std::string("NvOFFRUCProcess (feed frame N) failed: ") +
                                     std::to_string(status));
        }
    }

    // Step 2: Upload frame N+1 and interpolate between N and N+1.
    // SDK computes optical flow between frame N (from step 1) and frame N+1.
    // Output timestamp determines the interpolation position.
    convertYUV420PtoNV12(srcY2, srcU2, srcV2, resourcePool[RES_INPUT2],
                         w, h, strideY, strideUV, resourcePitches[RES_INPUT2]);
    {
        NvOFFRUC_PROCESS_IN_PARAMS inParams = {0};
        NvOFFRUC_PROCESS_OUT_PARAMS outParams = {0};

        inParams.stFrameDataInput.pFrame = (void*)&resourcePool[RES_INPUT2];
        inParams.stFrameDataInput.nTimeStamp = 1.0;
        inParams.stFrameDataInput.nCuSurfacePitch = resourcePitches[RES_INPUT2];
        // bSkipWarp = 0 (default)

        bool frameRepetition = false;
        outParams.stFrameDataOutput.pFrame = (void*)&resourcePool[RES_OUTPUT];
        outParams.stFrameDataOutput.nTimeStamp = timestamp;  // interpolation position between 0.0 and 1.0
        outParams.stFrameDataOutput.nCuSurfacePitch = resourcePitches[RES_OUTPUT];
        outParams.stFrameDataOutput.bHasFrameRepetitionOccurred = &frameRepetition;

        NvOFFRUC_STATUS status = NvOFFRUCProcess(hFRUC, &inParams, &outParams);
        if (status != NvOFFRUC_SUCCESS) {
            throw std::runtime_error(std::string("NvOFFRUCProcess (interpolate) failed: ") +
                                     std::to_string(status));
        }
    }

    // Synchronize to ensure GPU output is fully written before CPU reads it
    cuCtxSynchronize();

    // Download interpolated result from GPU
    convertNV12toYUV420P(resourcePool[RES_OUTPUT], dstY, dstU, dstV,
                         w, h, resourcePitches[RES_OUTPUT], strideY, strideUV);

    return true;
}

bool NvOFFRUCFilter::processARGB(const uint8_t* srcR1, const uint8_t* srcG1, const uint8_t* srcB1,
                                  const uint8_t* srcR2, const uint8_t* srcG2, const uint8_t* srcB2,
                                  uint8_t* dstR, uint8_t* dstG, uint8_t* dstB,
                                  int w, int h, int stride,
                                  double timestamp) {
    CUresult ctxResult = cuCtxSetCurrent(cuContext);
    if (ctxResult != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(ctxResult, &errStr);
        throw std::runtime_error(std::string("Failed to set CUDA context in processARGB: ") + errStr);
    }

    std::lock_guard<std::mutex> lock(processMutex);

    const int RES_INPUT1 = 0;
    const int RES_INPUT2 = 1;
    const int RES_OUTPUT = 2;

    // Step 1: Upload frame N (RGBS → RGBA packed) and feed to NvOFFRUC
    convertRGBStoARGB(srcR1, srcG1, srcB1, resourcePool[RES_INPUT1],
                      w, h, stride, resourcePitches[RES_INPUT1]);
    {
        NvOFFRUC_PROCESS_IN_PARAMS inParams = {0};
        NvOFFRUC_PROCESS_OUT_PARAMS outParams = {0};

        inParams.stFrameDataInput.pFrame = (void*)&resourcePool[RES_INPUT1];
        inParams.stFrameDataInput.nTimeStamp = 0.0;
        inParams.stFrameDataInput.nCuSurfacePitch = resourcePitches[RES_INPUT1];

        bool frameRepetition = false;
        outParams.stFrameDataOutput.pFrame = (void*)&resourcePool[RES_OUTPUT];
        outParams.stFrameDataOutput.nTimeStamp = 0.0;
        outParams.stFrameDataOutput.nCuSurfacePitch = resourcePitches[RES_OUTPUT];
        outParams.stFrameDataOutput.bHasFrameRepetitionOccurred = &frameRepetition;

        NvOFFRUC_STATUS status = NvOFFRUCProcess(hFRUC, &inParams, &outParams);
        if (status != NvOFFRUC_SUCCESS) {
            throw std::runtime_error(std::string("NvOFFRUCProcess ARGB (feed frame N) failed: ") +
                                     std::to_string(status));
        }
    }

    // Step 2: Upload frame N+1 and interpolate
    convertRGBStoARGB(srcR2, srcG2, srcB2, resourcePool[RES_INPUT2],
                      w, h, stride, resourcePitches[RES_INPUT2]);
    {
        NvOFFRUC_PROCESS_IN_PARAMS inParams = {0};
        NvOFFRUC_PROCESS_OUT_PARAMS outParams = {0};

        inParams.stFrameDataInput.pFrame = (void*)&resourcePool[RES_INPUT2];
        inParams.stFrameDataInput.nTimeStamp = 1.0;
        inParams.stFrameDataInput.nCuSurfacePitch = resourcePitches[RES_INPUT2];

        bool frameRepetition = false;
        outParams.stFrameDataOutput.pFrame = (void*)&resourcePool[RES_OUTPUT];
        outParams.stFrameDataOutput.nTimeStamp = timestamp;
        outParams.stFrameDataOutput.nCuSurfacePitch = resourcePitches[RES_OUTPUT];
        outParams.stFrameDataOutput.bHasFrameRepetitionOccurred = &frameRepetition;

        NvOFFRUC_STATUS status = NvOFFRUCProcess(hFRUC, &inParams, &outParams);
        if (status != NvOFFRUC_SUCCESS) {
            throw std::runtime_error(std::string("NvOFFRUCProcess ARGB (interpolate) failed: ") +
                                     std::to_string(status));
        }
    }

    cuCtxSynchronize();

    // Download interpolated result (RGBA packed → RGBS planes)
    convertARGBtoRGBS(resourcePool[RES_OUTPUT], dstR, dstG, dstB,
                      w, h, resourcePitches[RES_OUTPUT], stride);

    return true;
}

void NvOFFRUCFilter::destroy() {
    // Destroy NvOFFRUC instance
    if (hFRUC && NvOFFRUCDestroy) {
        NvOFFRUCDestroy(hFRUC);
        hFRUC = nullptr;
    }

    // Free CUDA resources
    if (cuContext) {
        // Ensure context is set for current thread
        cuCtxSetCurrent(cuContext);

        for (auto devPtr : resourcePool) {
            if (devPtr) {
                cuMemFree(devPtr);
            }
        }
        cuDevicePrimaryCtxRelease(cuDevice);
        cuContext = nullptr;
    }

    resourcePool.clear();
    resourcePitches.clear();

    // Unload DLL
    if (hDLL) {
        FreeLibrary(hDLL);
        hDLL = nullptr;
    }
}
