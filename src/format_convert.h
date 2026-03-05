#pragma once

#include <cuda.h>
#include <cstdint>

// Convert YUV420P8 planar format to NV12 semi-planar format
void convertYUV420PtoNV12(const uint8_t* srcY, const uint8_t* srcU, const uint8_t* srcV,
                          CUdeviceptr dstNV12, int width, int height,
                          int strideY, int strideUV, size_t dstPitch);

// Convert NV12 semi-planar format to YUV420P8 planar format
void convertNV12toYUV420P(CUdeviceptr srcNV12, uint8_t* dstY, uint8_t* dstU, uint8_t* dstV,
                          int width, int height, size_t srcPitch,
                          int strideY, int strideUV);

// Convert RGBS (3 float32 planes R,G,B) to packed RGBA uint8 for NvOFFRUC ARGBSurface
// srcR, srcG, srcB: Host pointers to float32 planar R, G, B (0.0-1.0 range)
// dstARGB: Device pointer to packed RGBA buffer (R,G,B,A bytes per pixel)
// width, height: Frame dimensions
// stride: Stride in bytes for each source plane
// dstPitch: Pitch in bytes for destination buffer
void convertRGBStoARGB(const uint8_t* srcR, const uint8_t* srcG, const uint8_t* srcB,
                      CUdeviceptr dstARGB, int width, int height,
                      int stride, size_t dstPitch);

// Convert packed RGBA uint8 to RGBS (3 float32 planes R,G,B)
// srcARGB: Device pointer to packed RGBA buffer
// dstR, dstG, dstB: Host pointers to float32 planar R, G, B
// width, height: Frame dimensions
// srcPitch: Pitch in bytes for source buffer
// stride: Stride in bytes for each destination plane
void convertARGBtoRGBS(CUdeviceptr srcARGB, uint8_t* dstR, uint8_t* dstG, uint8_t* dstB,
                      int width, int height, size_t srcPitch,
                      int stride);
