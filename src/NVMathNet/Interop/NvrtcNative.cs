// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Runtime.InteropServices;
using System.Text;

namespace NVMathNet.Interop;

/// <summary>Exception thrown when NVRTC fails; <see cref="Exception.Message"/> includes the compiler log.</summary>
/// <param name="code">The raw <c>nvrtcResult</c>.</param>
/// <param name="message">The error message.</param>
public sealed class NvrtcException(int code, string message) : Exception(message)
{
    /// <summary>The raw <c>nvrtcResult</c>.</summary>
    public int ErrorCode { get; } = code;
}

/// <summary>
/// Minimal bindings for NVRTC, the CUDA runtime compiler (<c>nvrtc64_130_0.dll</c> / <c>libnvrtc.so.13</c>), used to
/// compile device callbacks to LTO-IR. Signatures verified against <c>nvrtc.h</c> (CUDA 13.2).
/// </summary>
public static unsafe class NvrtcNative
{
    private const string LibWindows = "nvrtc64_130_0.dll";
    private const string LibLinux = "libnvrtc.so.13";

    private static readonly string LibName =
        RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? LibWindows : LibLinux;

    private static nint Fn(string name) => NativeLibraryLoader.GetExport(LibName, name);

    /// <summary>Returns the NVRTC version as (major, minor).</summary>
    public static (int Major, int Minor) Version()
    {
        int major, minor;
        Check(((delegate* unmanaged[Cdecl]<int*, int*, int>)Fn("nvrtcVersion"))(&major, &minor), "nvrtcVersion");
        return (major, minor);
    }

    /// <summary>
    /// Compiles CUDA C++ <paramref name="source"/> with <paramref name="options"/> (which should include
    /// <c>-dlto</c>) and returns the LTO-IR.
    /// </summary>
    /// <exception cref="NvrtcException">Compilation failed; the message holds the compiler log.</exception>
    public static byte[] CompileToLtoIr(string source, string programName, IReadOnlyList<string> options)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(options);
        nint prog = 0;
        nint[] optionPtrs = [.. options.Select(o => Marshal.StringToCoTaskMemUTF8(o))];
        nint src = Marshal.StringToCoTaskMemUTF8(source);
        nint name = Marshal.StringToCoTaskMemUTF8(programName);
        try
        {
            Check(((delegate* unmanaged[Cdecl]<nint*, nint, nint, int, nint, nint, int>)Fn("nvrtcCreateProgram"))(
                &prog, src, name, 0, 0, 0), "nvrtcCreateProgram");

            int result;
            fixed (nint* pOptions = optionPtrs)
            {
                result = ((delegate* unmanaged[Cdecl]<nint, int, nint*, int>)Fn("nvrtcCompileProgram"))(
                    prog, optionPtrs.Length, pOptions);
            }

            if (result != 0)
            {
                throw new NvrtcException(result, $"NVRTC compilation failed ({ErrorString(result)}):{Environment.NewLine}{GetLog(prog)}");
            }

            nuint size;
            Check(((delegate* unmanaged[Cdecl]<nint, nuint*, int>)Fn("nvrtcGetLTOIRSize"))(prog, &size), "nvrtcGetLTOIRSize");
            byte[] ltoir = new byte[(int)size];
            fixed (byte* p = ltoir)
            {
                Check(((delegate* unmanaged[Cdecl]<nint, byte*, int>)Fn("nvrtcGetLTOIR"))(prog, p), "nvrtcGetLTOIR");
            }

            return ltoir;
        }
        finally
        {
            if (prog != 0)
            {
                ((delegate* unmanaged[Cdecl]<nint*, int>)Fn("nvrtcDestroyProgram"))(&prog);
            }

            Marshal.FreeCoTaskMem(src);
            Marshal.FreeCoTaskMem(name);
            foreach (nint p in optionPtrs)
            {
                Marshal.FreeCoTaskMem(p);
            }
        }
    }

    private static string GetLog(nint prog)
    {
        nuint size;
        if (((delegate* unmanaged[Cdecl]<nint, nuint*, int>)Fn("nvrtcGetProgramLogSize"))(prog, &size) != 0 || size <= 1)
        {
            return string.Empty;
        }

        byte[] log = new byte[(int)size];
        fixed (byte* p = log)
        {
            if (((delegate* unmanaged[Cdecl]<nint, byte*, int>)Fn("nvrtcGetProgramLog"))(prog, p) != 0)
            {
                return string.Empty;
            }
        }

        return Encoding.UTF8.GetString(log, 0, log.Length - 1); // drop the terminating NUL
    }

    private static string ErrorString(int result) =>
        Marshal.PtrToStringUTF8(((delegate* unmanaged[Cdecl]<int, nint>)Fn("nvrtcGetErrorString"))(result)) ?? $"nvrtcResult {result}";

    private static void Check(int result, string function)
    {
        if (result != 0)
        {
            throw new NvrtcException(result, $"{function} failed: {ErrorString(result)}");
        }
    }
}
