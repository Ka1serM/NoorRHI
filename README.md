# NoorRHI

A small C++23 GPU API with a Vulkan backend and a WebGPU backend. The same app code runs on the desktop and in the
browser. Shaders are written in Slang and use pointers, bind groups and bindless handles.

```cpp
// shaders/Scale.h, included by C++ and by Slang
#include "NoorRHI/Shaders/ShaderTypes.h"
namespace Scale {
using namespace NoorRHI;
struct Arguments { Ptr<float> values; uint count; };
}
```

```slang
// shaders/Scale.slang
#include "Scale.h"
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const Scale::Arguments arguments = rootArguments<Scale::Arguments>();
    if (id.x < arguments.count)
        arguments.values[id.x] *= 2.0;
}
```

```cpp
#include "NoorRHI/NoorRHI.h"
#include "Scale.slang.h"

using namespace NoorRHI;

Device device;
ComputePipeline pipeline;
Buffer<float> values;
if (!device.open() || !pipeline.open(device, Scale::main) || !values.open(device, 1024))
    return 1;

CommandList list(device);
list.dispatch(pipeline, {1024}, Scale::Arguments{values.getPtr(), 1024});
std::expected<Token, Error> token = device.submit(std::move(list));
if (!token || !device.wait(*token))
    return 1;
```

```cmake
add_subdirectory(external/NoorRHI)
include(external/NoorRHI/cmake/NoorRHIShaders.cmake)
noorrhi_add_shaders(AppShaders shaders/Scale.slang)
target_link_libraries(app PRIVATE AppShaders)
```

## Pipeline constants

A switch that a shader tests, such as whether a scene has volumes, is a pipeline constant, not a second compiled copy of the
shader. A bool with `[vk::constant_id(n)]` becomes a Vulkan specialization constant and a WGSL `override`, and the driver
or the browser drops the branches that it turns off when the pipeline opens:

```slang
[vk::constant_id(0)] const bool hasVolumes = false;
```

`noorrhi_specialize_shader` names the masks that the app opens. Each entry point gets one `NoorRHI::Shader` per mask,
`<entry>S<mask>`, and all of them share the one module; bit n of the mask sets the constant with id n to true:

```cmake
noorrhi_specialize_shader(shaders/Scale.slang 1)
noorrhi_add_shaders(AppShaders shaders/Scale.slang)
```

Hardware ray tracing and cooperative matrices are the exception: a device without them rejects a module that uses them,
so a source that uses them compiles one module for each, and `Shader::getCode` picks one.

## Textures

A shader reads textures through bind groups or through bindless handles. Both work on both backends, and one list can
use both.

Bind groups are the fast path on WebGPU and on phones. Write the group as a struct of `Texture`, `UintTexture`,
`DepthTexture` and `TextureSampler` fields in a header that C++ and Slang include. A Slang module declares at most two
groups as `ParameterBlock`s, in the order of their indices. Open the images with `ImageUsage::Sampled`.

```cpp
// shaders/Blur.h
#include "NoorRHI/Shaders/ShaderTypes.h"
namespace Blur {
using namespace NoorRHI;
struct Source { Texture color; TextureSampler sampler; };
struct Arguments { float2 direction; };
}
```

```slang
// shaders/Blur.slang
#include "Blur.h"
ParameterBlock<Blur::Source> source;
[shader("fragment")]
float4 fragMain(float4 position : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    const Blur::Arguments arguments = rootArguments<Blur::Arguments>();
    return source.color.Sample(source.sampler, uv + arguments.direction);
}
```

```cpp
BindGroup source;
if (!source.open(device, Blur::Source{image, sampler}))
    return 1;
list.setBindGroup(0, source);
list.draw(pipeline, 3, 1, Blur::Arguments{{1.0f / width, 0.0f}});
```

A group stays bound for the next draws and dispatches of the list. A draw fails when its pipeline needs a group that is
not bound or that has another layout.

Bindless handles suit large sets of textures that a shader picks at run time. Open the image with
`ImageUsage::Bindless` and put `image.getSampledHandle()` and `sampler.getHandle()` in the arguments. On WebGPU the
handles go through texture pools, so they cost more than bind groups, and a stage of a browser has 16 sampled textures
for the pools and the groups together.

## Synchronization

- Each command sees the writes of the commands before it in the list. Each list sees the writes of the lists that were
  submitted before it on the same queue. The list records only the barriers that this needs. Each barrier waits only
  for the stages that ran and blocks only the stages of the next command.
- Copies of memory that does not overlap run without a barrier between them.
- Put independent commands between `beginConcurrent()` and `endConcurrent()`. Then they have no barriers between them.
  A command in the group must not read what another command in the group writes.
- Draws in one render pass do not see the writes of other draws in the same pass.
- To use the results of a list on another queue, give its token to `submit` as a wait.

## Autodiff

Slang autodiff works on both backends. Mark a function `[Differentiable]` and call `bwd_diff` on it. To get the
gradients of weights in a buffer, read each weight through a `[Differentiable]` load whose `[BackwardDerivative]` adds
the gradient with `atomicAdd` to an `AtomicPtr<float>`. `tests/shaders/Network.slang` gets the gradients of a small MLP
this way.

## Portability

- Use `SV_VulkanVertexID` and `SV_VulkanInstanceID` in vertex shaders. They include the first vertex and the first
  instance on both backends. `SV_VertexID` and `SV_InstanceID` do not agree between SPIR-V and WGSL.
- On WebGPU, index buffers and indirect commands of draws without a count must be in `BufferMemory::Plain`. The count
  of a count draw can be in atomic memory.
- On WebGPU, a count draw runs a small compute pass before its render pass to clear the commands past the count.
- `Queue::Async` uses a dedicated compute queue when Vulkan has one. On WebGPU it is the same queue.
- `openAsync` compiles a pipeline in the background. A draw or dispatch with a pipeline that is not ready fails.
- `CommandList::download` copies into a `Readback`. `isReady()` does not block, and `read()` waits for the copy.

## Linux

Install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and set `VULKAN_SDK`. It gives `slangc` and the Vulkan
headers. The WebGPU and web builds download the pinned Dawn and its dependencies with git and Python on the first
configure.

```sh
sudo dnf install clang lld libcxx-devel libcxx-static libcxxabi-static compiler-rt llvm-libunwind-devel \
    llvm-libunwind-static cmake ninja-build python3 wayland-devel libxkbcommon-devel
```

```sh
cmake --workflow --preset linux-release
cmake --workflow --preset linux-webgpu-release
```

## Windows

Install the Vulkan SDK, Python, and [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) with its `bin` folder in
PATH. The WebGPU build downloads the pinned Dawn and its dependencies with git and Python on the first configure.

```powershell
cmake --workflow --preset windows-release
cmake --workflow --preset windows-webgpu-release
```

## Web

The web build uses the Linux dependencies and an activated [emsdk](https://emscripten.org).

```sh
cmake --workflow --preset web-release
```
