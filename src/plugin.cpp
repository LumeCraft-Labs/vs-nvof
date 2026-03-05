#include <memory>
#include <semaphore>
#include <string>
#include "VapourSynth4.h"
#include "VSHelper4.h"
#include "nvoffruc_filter.h"

struct NvOFFRUCData {
    VSNode* node;
    VSNode* ssim;
    VSVideoInfo vi;
    int64_t factorNum;
    int64_t factorDen;
    int64_t factor;
    bool isRGBS;  // true = RGBS/ARGB path, false = YUV420P8/NV12 path
    bool sc;      // scene change detection
    bool skip;
    double skipThreshold;
    std::unique_ptr<NvOFFRUCFilter> filter;
    std::unique_ptr<std::counting_semaphore<>> semaphore;
};

static const VSFrame* VS_CC nvoffrucGetFrame(int n, int activationReason, void* instanceData,
                                              void** frameData, VSFrameContext* frameCtx,
                                              VSCore* core, const VSAPI* vsapi) {
    auto d = static_cast<NvOFFRUCData*>(instanceData);

    auto frameNum = static_cast<int>(n * d->factorDen / d->factorNum);
    auto remainder = n * d->factorDen % d->factorNum;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(frameNum, d->node, frameCtx);
        if (remainder != 0 && n < d->vi.numFrames - d->factor)
            vsapi->requestFrameFilter(frameNum + 1, d->node, frameCtx);

        if (d->skip)
            vsapi->requestFrameFilter(frameNum, d->ssim, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        auto src = vsapi->getFrameFilter(frameNum, d->node, frameCtx);
        VSFrame* dst = nullptr;

        if (remainder == 0 || n >= d->vi.numFrames - d->factor) {
            // No interpolation needed, just copy the frame
            dst = vsapi->copyFrame(src, core);
        } else {
            // Check scene change
            bool sceneChange = false;
            if (d->sc) {
                int err;
                sceneChange = !!vsapi->mapGetInt(vsapi->getFramePropertiesRO(src), "_SceneChangeNext", 0, &err);
            }

            // Check SSIM-based skip for static frames
            double ssimScore = -1.0;
            const VSFrame* ssimFrame = nullptr;
            if (d->skip) {
                ssimFrame = vsapi->getFrameFilter(frameNum, d->ssim, frameCtx);
                ssimScore = vsapi->mapGetFloat(vsapi->getFramePropertiesRO(ssimFrame), "float_ssim", 0, nullptr);
            }

            if (sceneChange || ssimScore >= d->skipThreshold) {
                dst = vsapi->copyFrame(src, core);
            } else {
            // Interpolation needed - get both source frames
            auto src2 = vsapi->getFrameFilter(frameNum + 1, d->node, frameCtx);

            const auto width = vsapi->getFrameWidth(src, 0);
            const auto height = vsapi->getFrameHeight(src, 0);

            // Create output frame
            dst = vsapi->newVideoFrame(&d->vi.format, d->vi.width, d->vi.height, src, core);

            // Calculate interpolation timestamp (0.0 to 1.0)
            double timestamp = static_cast<double>(remainder) / d->factorNum;

            // Acquire semaphore to limit concurrent GPU operations
            d->semaphore->acquire();

            try {
                if (d->isRGBS) {
                    // RGBS path: 3 float32 planes (R, G, B)
                    const auto stride = vsapi->getStride(src, 0);

                    auto srcR1 = vsapi->getReadPtr(src, 0);
                    auto srcG1 = vsapi->getReadPtr(src, 1);
                    auto srcB1 = vsapi->getReadPtr(src, 2);

                    auto srcR2 = vsapi->getReadPtr(src2, 0);
                    auto srcG2 = vsapi->getReadPtr(src2, 1);
                    auto srcB2 = vsapi->getReadPtr(src2, 2);

                    auto dstR = vsapi->getWritePtr(dst, 0);
                    auto dstG = vsapi->getWritePtr(dst, 1);
                    auto dstB = vsapi->getWritePtr(dst, 2);

                    d->filter->processARGB(srcR1, srcG1, srcB1, srcR2, srcG2, srcB2,
                                           dstR, dstG, dstB,
                                           width, height, stride, timestamp);
                } else {
                    // YUV420P8 path: Y, U, V planes
                    const auto strideY = vsapi->getStride(src, 0);
                    const auto strideUV = vsapi->getStride(src, 1);

                    auto srcY = vsapi->getReadPtr(src, 0);
                    auto srcU = vsapi->getReadPtr(src, 1);
                    auto srcV = vsapi->getReadPtr(src, 2);

                    auto srcY2 = vsapi->getReadPtr(src2, 0);
                    auto srcU2 = vsapi->getReadPtr(src2, 1);
                    auto srcV2 = vsapi->getReadPtr(src2, 2);

                    auto dstY = vsapi->getWritePtr(dst, 0);
                    auto dstU = vsapi->getWritePtr(dst, 1);
                    auto dstV = vsapi->getWritePtr(dst, 2);

                    d->filter->processNV12(srcY, srcU, srcV, srcY2, srcU2, srcV2,
                                           dstY, dstU, dstV,
                                           width, height, strideY, strideUV, timestamp);
                }
            } catch (const std::exception& e) {
                d->semaphore->release();
                vsapi->freeFrame(src);
                vsapi->freeFrame(src2);
                vsapi->freeFrame(dst);
                vsapi->setFilterError(("NvOFFRUC processing error: " + std::string(e.what())).c_str(), frameCtx);
                return nullptr;
            }

            d->semaphore->release();
            vsapi->freeFrame(src2);
        } // end else (not scene change / skip)
            if (ssimFrame)
                vsapi->freeFrame(ssimFrame);
        }

        // Update frame duration properties
        auto props = vsapi->getFramePropertiesRW(dst);
        int errNum, errDen;
        auto durationNum = vsapi->mapGetInt(props, "_DurationNum", 0, &errNum);
        auto durationDen = vsapi->mapGetInt(props, "_DurationDen", 0, &errDen);
        if (!errNum && !errDen) {
            vsh::muldivRational(&durationNum, &durationDen, d->factorDen, d->factorNum);
            vsapi->mapSetInt(props, "_DurationNum", durationNum, maReplace);
            vsapi->mapSetInt(props, "_DurationDen", durationDen, maReplace);
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return nullptr;
}

static void VS_CC nvoffrucFree(void* instanceData, VSCore* core, const VSAPI* vsapi) {
    auto d = static_cast<NvOFFRUCData*>(instanceData);
    vsapi->freeNode(d->node);
    if (d->ssim)
        vsapi->freeNode(d->ssim);
    delete d;
}

static void VS_CC nvoffrucCreate(const VSMap* in, VSMap* out, void* userData,
                                  VSCore* core, const VSAPI* vsapi) {
    auto d = std::make_unique<NvOFFRUCData>();

    try {
        d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
        d->vi = *vsapi->getVideoInfo(d->node);
        int err;

        // Validate input format: YUV420P8 or RGBS
        bool isRGBS = false;
        if (vsh::isConstantVideoFormat(&d->vi)) {
            if (d->vi.format.colorFamily == cfRGB &&
                d->vi.format.sampleType == stFloat &&
                d->vi.format.bitsPerSample == 32 &&
                d->vi.format.subSamplingW == 0 &&
                d->vi.format.subSamplingH == 0) {
                isRGBS = true;
            } else if (d->vi.format.colorFamily == cfYUV &&
                       d->vi.format.sampleType == stInteger &&
                       d->vi.format.bitsPerSample == 8 &&
                       d->vi.format.subSamplingW == 1 &&
                       d->vi.format.subSamplingH == 1) {
                isRGBS = false;
            } else {
                throw "only YUV420P8 or RGBS format input supported";
            }
        } else {
            throw "only constant format input supported";
        }
        d->isRGBS = isRGBS;

        if (d->vi.numFrames < 2) {
            throw "clip must have at least 2 frames";
        }

        // Get parameters
        auto factorNum = vsapi->mapGetInt(in, "factor_num", 0, &err);
        if (err)
            factorNum = 2;

        auto factorDen = vsapi->mapGetInt(in, "factor_den", 0, &err);
        if (err)
            factorDen = 1;

        auto gpuId = vsapi->mapGetIntSaturated(in, "gpu_id", 0, &err);
        if (err)
            gpuId = 0;

        auto gpuThread = vsapi->mapGetIntSaturated(in, "gpu_thread", 0, &err);
        if (err)
            gpuThread = 2;

        d->sc = !!vsapi->mapGetInt(in, "sc", 0, &err);
        if (err)
            d->sc = false;

        d->skip = !!vsapi->mapGetInt(in, "skip", 0, &err);
        if (err)
            d->skip = false;

        d->skipThreshold = vsapi->mapGetFloat(in, "skip_threshold", 0, &err);
        if (err)
            d->skipThreshold = 0.999;

        d->ssim = nullptr;

        // Validate parameters
        if (factorNum < 1)
            throw "factor_num must be at least 1";

        if (factorDen < 1)
            throw "factor_den must be at least 1";

        if (gpuThread < 1)
            throw "gpu_thread must be at least 1";

        if (d->skipThreshold < 0.0 || d->skipThreshold > 1.0)
            throw "skip_threshold must be between 0.0 and 1.0 (inclusive)";

        // Calculate new frame count and frame rate
        d->factorNum = factorNum;
        d->factorDen = factorDen;
        d->factor = factorNum / factorDen;

        auto oldNumFrames = d->vi.numFrames;

        if (d->vi.numFrames > INT_MAX / factorNum)
            throw "resulting clip is too long";

        d->vi.numFrames = static_cast<int>((d->vi.numFrames * factorNum + factorDen - 1) / factorDen);

        if (d->vi.fpsNum && d->vi.fpsDen) {
            vsh::muldivRational(&d->vi.fpsNum, &d->vi.fpsDen, factorNum, factorDen);
        }

        // Initialize NvOFFRUC filter
        NvOFFRUCSurfaceFormat surfFmt = isRGBS ? ARGBSurface : NV12Surface;
        d->filter = std::make_unique<NvOFFRUCFilter>();
        if (!d->filter->init(d->vi.width, d->vi.height, gpuId, surfFmt)) {
            throw "failed to initialize NvOFFRUC filter";
        }

        // Create semaphore for GPU thread limiting
        d->semaphore = std::make_unique<std::counting_semaphore<>>(gpuThread);

        // Build VMAF SSIM pipeline for skip detection
        if (d->skip) {
            auto vmaf = vsapi->getPluginByID("com.holywu.vmaf", core);
            if (!vmaf)
                throw "VMAF plugin is required when skip=True";

            auto args = vsapi->createMap();
            vsapi->mapSetNode(args, "clip", d->node, maReplace);
            vsapi->mapSetInt(args, "width", (std::min)(d->vi.width, 512), maReplace);
            vsapi->mapSetInt(args, "height", (std::min)(d->vi.height, 512), maReplace);
            vsapi->mapSetInt(args, "format", pfYUV420P8, maReplace);
            if (isRGBS)
                vsapi->mapSetData(args, "matrix_s", "709", -1, dtUtf8, maReplace);

            auto ret = vsapi->invoke(vsapi->getPluginByID(VSH_RESIZE_PLUGIN_ID, core), "Bicubic", args);
            if (vsapi->mapGetError(ret)) {
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(args);
                vsapi->freeMap(ret);
                return;
            }

            vsapi->clearMap(args);
            auto reference = vsapi->mapGetNode(ret, "clip", 0, nullptr);
            vsapi->mapSetNode(args, "clip", reference, maReplace);
            vsapi->mapSetInt(args, "frames", oldNumFrames - 1, maReplace);

            vsapi->freeMap(ret);
            ret = vsapi->invoke(vsapi->getPluginByID(VSH_STD_PLUGIN_ID, core), "DuplicateFrames", args);
            if (vsapi->mapGetError(ret)) {
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(args);
                vsapi->freeMap(ret);
                return;
            }

            vsapi->clearMap(args);
            vsapi->mapConsumeNode(args, "clip", vsapi->mapGetNode(ret, "clip", 0, nullptr), maReplace);
            vsapi->mapSetInt(args, "first", 1, maReplace);

            vsapi->freeMap(ret);
            ret = vsapi->invoke(vsapi->getPluginByID(VSH_STD_PLUGIN_ID, core), "Trim", args);
            if (vsapi->mapGetError(ret)) {
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(args);
                vsapi->freeMap(ret);
                return;
            }

            vsapi->clearMap(args);
            vsapi->mapConsumeNode(args, "reference", reference, maReplace);
            vsapi->mapConsumeNode(args, "distorted", vsapi->mapGetNode(ret, "clip", 0, nullptr), maReplace);
            vsapi->mapSetInt(args, "feature", 2, maReplace);

            vsapi->freeMap(ret);
            ret = vsapi->invoke(vmaf, "Metric", args);
            if (vsapi->mapGetError(ret)) {
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(args);
                vsapi->freeMap(ret);
                return;
            }

            d->ssim = vsapi->mapGetNode(ret, "clip", 0, nullptr);
            vsapi->freeMap(args);
            vsapi->freeMap(ret);
        }

        // Create filter
        std::vector<VSFilterDependency> deps = {{d->node, rpGeneral}};
        vsapi->createVideoFilter(out, "NVOFFRUC", &d->vi, nvoffrucGetFrame, nvoffrucFree,
                                 fmParallel, deps.data(), static_cast<int>(deps.size()),
                                 d.get(), core);
        d.release();

    } catch (const char* error) {
        vsapi->mapSetError(out, ("NVOFFRUC: " + std::string(error)).c_str());
        vsapi->freeNode(d->node);
    } catch (const std::exception& e) {
        vsapi->mapSetError(out, ("NVOFFRUC: " + std::string(e.what())).c_str());
        vsapi->freeNode(d->node);
    }
}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
    vspapi->configPlugin("com.nvidia.nvoffruc", "nvoffruc",
                         "NVIDIA Optical Flow Frame Rate Up-Conversion",
                         VS_MAKE_VERSION(1, 0), VAPOURSYNTH_API_VERSION, 0, plugin);

    vspapi->registerFunction("NVOFFRUC",
                             "clip:vnode;"
                             "factor_num:int:opt;"
                             "factor_den:int:opt;"
                             "sc:int:opt;"
                             "skip:int:opt;"
                             "skip_threshold:float:opt;"
                             "gpu_id:int:opt;"
                             "gpu_thread:int:opt;",
                             "clip:vnode;",
                             nvoffrucCreate, nullptr, plugin);
}
