// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using NVMathNet.Interop;

namespace NVMathNet.Fft;

/// <summary>
/// A cuFFT load (prolog) or store (epilog) device callback in LTO-IR form, attached through
/// <see cref="FftOptions.Prolog"/> / <see cref="FftOptions.Epilog"/> and linked into the FFT kernel by cuFFT
/// (nvmath-python <c>compile_prolog</c> / <c>compile_epilog</c>). Create one from CUDA C++ source with
/// <see cref="Compile"/>, or from LTO-IR built offline with the constructor.
/// <para>
/// A prolog returns the input element at <c>offset</c>; an epilog stores <c>element</c> at <c>offset</c>:
/// </para>
/// <code>
/// __device__ cufftComplex my_prolog(void* dataIn, unsigned long long offset, void* callerInfo, void* sharedPtr);
/// __device__ void my_epilog(void* dataOut, unsigned long long offset, cufftComplex element, void* callerInfo, void* sharedPtr);
/// </code>
/// The element type follows <see cref="Type"/>: <c>cufftComplex</c> / <c>cufftDoubleComplex</c> for complex data and
/// <c>cufftReal</c> / <c>cufftDoubleReal</c> for real data (the prolog of R2C and the epilog of C2R). A C2R prolog
/// reads from the plan's private copy of the input, so <c>dataIn</c> is not the caller's buffer.
/// </summary>
public sealed class FftCallback
{
    /// <summary>
    /// Type definitions that <see cref="Compile"/> places before the source, so it can use the cuFFT element types
    /// without including <c>cufft.h</c> (which NVRTC cannot find).
    /// </summary>
    public const string Prelude =
        "typedef float2 cufftComplex;\n" +
        "typedef double2 cufftDoubleComplex;\n" +
        "typedef float cufftReal;\n" +
        "typedef double cufftDoubleReal;\n";

    /// <summary>
    /// Creates a callback from LTO-IR built offline (for example <c>nvcc -dlto -rdc=true -arch=compute_XX</c>). The
    /// LTO-IR must define the callback under <see cref="CanonicalName"/> for <paramref name="type"/>, with C++
    /// linkage (not <c>extern "C"</c>): with any other name cuFFT has to generate a wrapper itself, which fails with
    /// <c>CUFFT_NVRTC_FAILURE</c> in the cuFFT that ships with CUDA 13.2. <see cref="Compile"/> adds that wrapper for you.
    /// </summary>
    /// <param name="ltoIr">LTO-IR defining <see cref="CanonicalName"/>(<paramref name="type"/>).</param>
    /// <param name="type">What the callback loads or stores.</param>
    /// <param name="callerInfo">Device pointer passed to the callback as <c>callerInfo</c>; 0 for none.</param>
    public FftCallback(byte[] ltoIr, CuFftCallbackType type, nint callerInfo = 0)
    {
        ArgumentNullException.ThrowIfNull(ltoIr);
        if (ltoIr.Length == 0)
        {
            throw new ArgumentException("The LTO-IR is empty.", nameof(ltoIr));
        }

        if (!Enum.IsDefined(type))
        {
            throw new ArgumentOutOfRangeException(nameof(type));
        }

        LtoIr = (byte[])ltoIr.Clone();
        Type = type;
        CallerInfo = callerInfo;
    }

    /// <summary>The LTO-IR.</summary>
    public byte[] LtoIr { get; }

    /// <summary>What the callback loads or stores; must match the transform it is attached to.</summary>
    public CuFftCallbackType Type { get; }

    /// <summary>Whether this is a load (prolog) callback rather than a store (epilog) callback.</summary>
    public bool IsLoad => Type <= CuFftCallbackType.LoadRealDouble;

    /// <summary>The symbol cuFFT links against: <see cref="CanonicalName"/>(<see cref="Type"/>).</summary>
    public string SymbolName => CanonicalName(Type);

    /// <summary>Device pointer passed to the callback as <c>callerInfo</c>.</summary>
    public nint CallerInfo { get; }

    /// <summary>Returns a copy of this callback with a different <see cref="CallerInfo"/>, reusing the LTO-IR.</summary>
    /// <param name="callerInfo">The new device pointer.</param>
    public FftCallback WithCallerInfo(nint callerInfo) => new(LtoIr, Type, callerInfo);

    /// <summary>
    /// The name cuFFT expects for a callback of <paramref name="type"/>, e.g. <c>cufftJITCallbackLoadComplex</c> or
    /// <c>cufftJITCallbackStoreDoubleReal</c>.
    /// </summary>
    public static string CanonicalName(CuFftCallbackType type) => type switch
    {
        CuFftCallbackType.LoadComplex => "cufftJITCallbackLoadComplex",
        CuFftCallbackType.LoadComplexDouble => "cufftJITCallbackLoadDoubleComplex",
        CuFftCallbackType.LoadReal => "cufftJITCallbackLoadReal",
        CuFftCallbackType.LoadRealDouble => "cufftJITCallbackLoadDoubleReal",
        CuFftCallbackType.StoreComplex => "cufftJITCallbackStoreComplex",
        CuFftCallbackType.StoreComplexDouble => "cufftJITCallbackStoreDoubleComplex",
        CuFftCallbackType.StoreReal => "cufftJITCallbackStoreReal",
        CuFftCallbackType.StoreRealDouble => "cufftJITCallbackStoreDoubleReal",
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };

    /// <summary>The element type (<c>cufftComplex</c>, <c>cufftDoubleReal</c>, ...) of a callback of <paramref name="type"/>.</summary>
    public static string ElementTypeName(CuFftCallbackType type) => type switch
    {
        CuFftCallbackType.LoadComplex or CuFftCallbackType.StoreComplex => "cufftComplex",
        CuFftCallbackType.LoadComplexDouble or CuFftCallbackType.StoreComplexDouble => "cufftDoubleComplex",
        CuFftCallbackType.LoadReal or CuFftCallbackType.StoreReal => "cufftReal",
        CuFftCallbackType.LoadRealDouble or CuFftCallbackType.StoreRealDouble => "cufftDoubleReal",
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };

    /// <summary>
    /// Compiles CUDA C++ <paramref name="source"/> to LTO-IR with NVRTC (<c>nvrtc64_130_0.dll</c> /
    /// <c>libnvrtc.so.13</c>) for the current device. <see cref="Prelude"/> is prepended and, unless
    /// <paramref name="functionName"/> already is the canonical name, a wrapper with the canonical name that calls
    /// <paramref name="functionName"/> is appended. cuFFT links the callback with nvJitLink at plan time.
    /// </summary>
    /// <param name="source">CUDA C++ source defining the callback (C++ or <c>extern "C"</c> linkage).</param>
    /// <param name="functionName">Name of the callback function in <paramref name="source"/>.</param>
    /// <param name="type">What the callback loads or stores, which sets its element type.</param>
    /// <param name="callerInfo">Device pointer passed to the callback as <c>callerInfo</c>; 0 for none.</param>
    /// <param name="extraOptions">Additional NVRTC options, e.g. <c>-use_fast_math</c>.</param>
    /// <returns>The compiled callback.</returns>
    /// <exception cref="NvrtcException">Compilation failed; the message holds the compiler log.</exception>
    public static FftCallback Compile(
        string source, string functionName, CuFftCallbackType type, nint callerInfo = 0, IEnumerable<string>? extraOptions = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(functionName);
        string canonical = CanonicalName(type);
        string element = ElementTypeName(type);
        string wrapper = functionName == canonical ? string.Empty
            : type <= CuFftCallbackType.LoadRealDouble
                ? $"\n__device__ {element} {canonical}(void* a, unsigned long long i, void* info, void* smem) {{ return {functionName}(a, i, info, smem); }}\n"
                : $"\n__device__ void {canonical}(void* a, unsigned long long i, {element} e, void* info, void* smem) {{ {functionName}(a, i, e, info, smem); }}\n";

        var (major, minor) = CudaDevice.GetCurrent().ComputeCapability;
        List<string> options = ["-dlto", "-rdc=true", $"-arch=compute_{major}{minor}", "-std=c++17"];
        if (extraOptions is not null)
        {
            options.AddRange(extraOptions);
        }

        byte[] ltoIr = NvrtcNative.CompileToLtoIr(Prelude + source + wrapper, functionName + ".cu", options);
        NVMathLog.Debug("Fft", () => $"Compiled callback '{functionName}' ({canonical}) to {ltoIr.Length} bytes of LTO-IR for compute_{major}{minor}.");
        return new FftCallback(ltoIr, type, callerInfo);
    }
}
