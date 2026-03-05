# VapourSynth NvOFFRUC Plugin

NVIDIA Optical Flow Frame Rate Up-Conversion (NvOFFRUC) plugin for VapourSynth on Windows.

## 功能特性

- 使用 NVIDIA 硬件加速光流技术进行帧插值
- 支持 YUV420P8 和 RGBS 格式
- 基于 CUDA 的高性能 GPU 加速
- 支持任意有理数倍率（如 2x, 2.5x, 3x 等）
- 场景切换检测，避免跨场景插帧
- 基于 SSIM 的静态帧跳过，减少不必要的计算
- 支持多 GPU 并发处理

## 系统要求

### 硬件要求
- NVIDIA GPU（Turing 架构或更新）
  - GeForce RTX 20 系列或更高
  - 支持 NVIDIA Optical Flow SDK
- 足够的 GPU 显存（取决于视频分辨率）

### 软件要求
- Windows 10 或更高版本
- NVIDIA 驱动程序（支持 Optical Flow 的版本）
- VapourSynth R55 或更高版本
- CUDA Runtime 11.0 或更高版本
- （可选）[VapourSynth-VMAF](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-VMAF) 插件（使用 `skip` 参数时需要）

## 编译

### 编译依赖

1. **CUDA Toolkit 11.0+**
   - 下载：https://developer.nvidia.com/cuda-downloads
   - 安装时确保包含 CUDA 开发工具与 Visual Studio 支持

2. **Visual Studio 2022**
   - 需要 C++ 桌面开发工作负载
   - 确保安装了 MSVC 编译器

### 编译步骤

```bash
cd vs-nvoffruc
mkdir build
cd build

"C:/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe" .. -G "Visual Studio 17 2022" -A x64

"C:/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe" --build . --config Release
```

## 安装

1. 将编译好的 `vs-nvoffruc.dll` 复制到 VapourSynth 插件目录：

2. 复制运行时依赖到同一目录：
   - `NvOFFRUC.dll`（可从 Optical_Flow_SDK 获取）
   - `cudart64_110.dll`

## 使用方法

### 函数签名

```python
nvoffruc.NVOFFRUC(vnode clip[, int factor_num=2, int factor_den=1, bint sc=False, bint skip=False, float skip_threshold=0.999, int gpu_id=0, int gpu_thread=2])
```

### 基本用法

```python
import vapoursynth as vs
from vapoursynth import core

clip = video_in
clip = core.resize.Bicubic(clip, format=vs.YUV420P8)

clip = core.nvoffruc.NVOFFRUC(clip)

clip.set_output()
```

### 参数说明

- **clip**: 输入视频片段。支持 YUV420P8 和 RGBS 格式。

- **factor_num**, **factor_den**: 帧率倍增因子（分子/分母）。最终帧率 = 原始帧率 × factor_num / factor_den。例如 `factor_num=5, factor_den=2` 表示 2.5 倍帧率。

- **sc**: 场景切换检测。启用后，当检测到场景切换时跳过插帧，直接复制源帧。需要预先对输入使用 `misc.SCDetect` 设置 `_SceneChangeNext` 帧属性。

- **skip**: 跳过静态帧的插帧。启用后，通过 SSIM 比较相邻帧，如果相似度超过阈值则跳过插帧。需要安装 [VMAF](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-VMAF) 插件。

- **skip_threshold**: SSIM 阈值，用于判断当前帧与下一帧是否为静态帧。取值范围 0.0-1.0，默认 0.999。值越高越严格（仅跳过几乎完全相同的帧）。

- **gpu_id**: CUDA 设备 ID。0 表示第一个 GPU。

- **gpu_thread**: 并发 GPU 操作数。控制同时处理的帧数，较高的值可能提高吞吐量但会占用更多 GPU 内存。建议值 2-4。

### 使用示例

```python
import vapoursynth as vs
from vapoursynth import core

# 加载视频
clip = core.lsmas.LWLibavSource("input.mp4")

# 转换为 YUV420P8
if clip.format.id != vs.YUV420P8:
    clip = core.resize.Bicubic(clip, format=vs.YUV420P8)

# 场景检测
clip = core.misc.SCDetect(clip, threshold=0.1)

# 帧率插值（24fps → 60fps，带场景检测和静态帧跳过）
clip = core.nvoffruc.NVOFFRUC(
    clip,
    factor_num=5,
    factor_den=2,
    sc=True,
    skip=True,
    skip_threshold=0.999
)

# 输出
clip.set_output()
```

## 故障排除

### 插件加载失败

**错误**: "Failed to load NvOFFRUC.dll"

**解决方案**:
- 确保 `NvOFFRUC.dll` 和 `cudart64_110.dll` 在插件目录或系统 PATH 中
- 检查 NVIDIA 驱动是否支持 Optical Flow

### CUDA 初始化失败

**错误**: "CUDA initialization failed"

**解决方案**:
- 确保安装了 CUDA Runtime 11.0+
- 检查 GPU 是否支持 CUDA
- 更新 NVIDIA 驱动程序

### 格式不支持

**错误**: "only YUV420P8 or RGBS format input supported"

**解决方案**:
```python
# 转换为 YUV420P8 输入
clip = core.resize.Bicubic(clip, format=vs.YUV420P8)
# 或转换为 RGBS 输入
clip = core.resize.Bicubic(clip, format=vs.RGBS)
```

### GPU 内存不足

**错误**: "Failed to allocate CUDA memory"

**解决方案**:
- 降低 `gpu_thread` 参数值
- 处理较低分辨率的视频
- 使用显存更大的 GPU

### VMAF 插件未安装

**错误**: "VMAF plugin is required when skip=True"

**解决方案**:
- 安装 [VapourSynth-VMAF](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-VMAF) 插件

## 限制

- 仅支持 Windows 平台
- 仅支持 NVIDIA GPU（Turing 架构或更新）
- 需要 NVIDIA Optical Flow SDK 支持

## 许可证

本项目使用 未知 许可证。

## 致谢

- NVIDIA Optical Flow SDK

## 相关链接

- [VapourSynth](http://www.vapoursynth.com/)
- [NVIDIA Optical Flow SDK](https://developer.nvidia.com/opticalflow-sdk)
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)
