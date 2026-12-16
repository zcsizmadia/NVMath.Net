# FFT — `NVMathNet.Fft`

## Memory layout

Unlike the BLAS-style modules, FFT shapes are **row-major** (cuFFT convention): in a shape such as `[batch, n]` the **last** axis is contiguous in memory. `axes` selects the dimensions to transform; they must be ascending, contiguous and include the first or last dimension. Transforming a leading axis (for example `shape [8, 3]`, `axes [0]`) uses a strided layout. For R2C the shape is the real input; for C2R it is the real output, and the half-spectrum has `n/2 + 1` bins along the last transformed axis.

## Enums

```csharp
enum FftDirection { Forward = -1, Inverse = 1 }
enum FftType { C2C, R2C, C2R }
enum LastAxisParity { Even, Odd }
enum FftNormalization { None, Backward, Forward, Orthonormal }
```

## `FftOptions`

| Property | Type | Default | Description |
|---|---|---|---|
| `FftType` | `FftType?` | `null` (auto) | Transform type. |
| `InPlace` | `bool` | `false` | Execute in-place. |
| `LastAxisParity` | `LastAxisParity` | `Even` | Parity of the last axis for R2C/C2R. |
| `DeviceId` | `int` | `0` | GPU device index. |
| `Blocking` | `bool` | `false` | Synchronise after execution. |
| `Normalization` | `FftNormalization` | `None` | Output scaling: `None` (cuFFT behaviour), `Backward` (1/N on inverse), `Forward` (1/N on forward), `Orthonormal` (1/√N on both). R2C counts as forward and C2R as inverse. |

## `Fft` (class)

Stateful cuFFT plan wrapper. Implements `IAsyncDisposable`, `IDisposable`.

| Member | Description |
|---|---|
| `Fft(long[] shape, int[]? axes = null, FftOptions? options = null, CudaStream? stream = null, bool doublePrecision = false)` | Creates a plan descriptor. `axes` selects which dimensions to transform (`null` = all); they must be ascending, contiguous and include the first or last dimension (negative values allowed). Batched trailing- and leading-axis layouts are supported. |
| `Task PlanAsync(CancellationToken ct = default)` | Builds the cuFFT plan. |
| `void Plan()` | Synchronous plan creation. |
| `Task ExecuteAsync(FftDirection direction = Forward, CancellationToken ct = default)` | Executes the transform. |
| `void Execute(FftDirection direction = Forward)` | Synchronous execution. |
| `void ResetOperand(nint inputPtr, nint outputPtr)` | Changes data pointers without replanning. |
| `void ReleaseOperands()` | Forgets the operand pointers and frees the C2R input copy while keeping the plan (`release_operands`). Repeated calls do nothing; executing without operands throws `InvalidOperationException`. |
| `ulong WorkspaceSize` | cuFFT work-area size in bytes (0 before planning). |
| `static ulong EstimateWorkspaceSize(long[] shape, int[]? axes = null, FftOptions? options = null, bool doublePrecision = false)` | Work-area size a plan for this problem would need, without allocating device memory (`nvmath.fft.estimate_workspace_size`). |
| `Task SynchronizeAsync(CancellationToken ct = default)` | Synchronises the stream. |

Complex-to-real (C2R) plans execute from a private copy of the input, because cuFFT may overwrite the input of an out-of-place C2R transform. The caller's half-spectrum is left unchanged and repeated executions give the same result; the copy costs one extra buffer the size of the input.

### Static Helpers

| Method | Description |
|---|---|
| `static Task<DeviceBuffer<Complex>> FftAsync(...)` | One-shot forward C2C FFT. Returns new output buffer. |
| `static Task<DeviceBuffer<Complex>> IFftAsync(...)` | One-shot inverse C2C FFT. |
| `static Task<DeviceBuffer<Complex>> RFftAsync(DeviceBuffer<double> input, long[] shape, ...)` | Double-precision real-to-complex FFT. Output length = `n/2+1` along the last axis. |
| `static Task<DeviceBuffer<float>> RFftAsync(DeviceBuffer<float> input, long[] shape, ...)` | Single-precision real-to-complex FFT. .NET has no single-precision complex type, so the result is interleaved `(re, im)` floats (`2 * (n/2+1)` per row). |
| `static Task<DeviceBuffer<double>> IRFftAsync(DeviceBuffer<Complex> input, long[] outputShape, ...)` | Double-precision complex-to-real inverse FFT. |
| `static Task<DeviceBuffer<float>> IRFftAsync(DeviceBuffer<float> input, long[] outputShape, ...)` | Single-precision complex-to-real inverse FFT; input is interleaved `(re, im)` floats. |

## `FftPlanCache` (static)

The one-shot helpers (`FftAsync`, `IFftAsync`, `RFftAsync`, `IRFftAsync`) reuse idle cuFFT plans for repeated problems (same device, shape, axes, type, precision, in-place flag and normalization), so only the first call pays for plan creation. Concurrent calls each get their own plan. Cached plans run on a private stream; when you pass a `stream` the plan waits for the work already queued on it. Plans made with the `Fft` constructor are never cached.

| Member | Description |
|---|---|
| `bool Enabled` | Caching on or off (default `true`). |
| `int MaxEntries` | Idle plans kept (default 16); beyond it the least recently used plan is disposed. |
| `int Count`, `long Hits`, `long Misses` | Observability. |
| `void Clear()` | Disposes all idle plans (freeing their work areas) and resets the counters. |

## Callbacks (`FftCallback`)

Device callbacks run inside the cuFFT kernel to load each input element (`FftOptions.Prolog`) or store each output element (`FftOptions.Epilog`), like nvmath-python's `prolog` / `epilog`. They are compiled to LTO-IR and linked by cuFFT when the plan is made, so they cost no extra memory pass.

```csharp
const string source = """
    __device__ cufftComplex scale(void* data, unsigned long long offset, void* callerInfo, void* shared)
    {
        cufftComplex v = ((cufftComplex*)data)[offset];
        float s = *(float*)callerInfo;
        v.x *= s; v.y *= s;
        return v;
    }
    """;
var prolog = FftCallback.Compile(source, "scale", CuFftCallbackType.LoadComplex, callerInfo: scaleBuffer.PointerAsInt);
using var fft = new Fft(shape, options: new FftOptions { Prolog = prolog });
```

| Member | Description |
|---|---|
| `static FftCallback Compile(string source, string functionName, CuFftCallbackType type, nint callerInfo = 0, IEnumerable<string>? extraOptions = null)` | Compiles CUDA C++ to LTO-IR with NVRTC for the current device. `FftCallback.Prelude` (`cufftComplex`, `cufftDoubleComplex`, `cufftReal`, `cufftDoubleReal`) is prepended; the function may have C++ or `extern "C"` linkage. Compilation errors throw `NvrtcException` with the compiler log. |
| `FftCallback(byte[] ltoIr, CuFftCallbackType type, nint callerInfo = 0)` | Uses LTO-IR built offline. It must define `FftCallback.CanonicalName(type)` (e.g. `cufftJITCallbackLoadComplex`) with C++ linkage. |
| `CuFftCallbackType Type`, `string SymbolName`, `nint CallerInfo`, `WithCallerInfo(nint)` | Callback kind, linked symbol and the device pointer passed as `callerInfo`. |

The callback kind must match the transform: a prolog loads the input type (real for R2C, complex otherwise) and an epilog stores the output type (real for C2R, complex otherwise), in the plan's precision; a mismatch throws `ArgumentException` when the plan is made. A C2R prolog reads from the plan's private copy of the input. Plans with callbacks are not cached by `FftPlanCache`, and they are made one at a time (cuFFT fails with `CUFFT_NVJITLINK_FAILURE` when a callback plan is made while other plans are being made).

Requirements: NVRTC (`nvrtc64_130_0.dll` / `libnvrtc.so.13`) for `Compile`, and nvJitLink (`nvJitLink_130_0.dll` / `libnvJitLink.so.13`), which cuFFT loads to link the callback; both ship with the CUDA Toolkit. Name the callback through `Compile` (or use the canonical name): with any other symbol name, cuFFT generates its own wrapper, and that fails with `CUFFT_NVRTC_FAILURE` in the cuFFT of CUDA 13.2.
