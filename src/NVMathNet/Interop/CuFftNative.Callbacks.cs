// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Runtime.InteropServices;

namespace NVMathNet.Interop;

/// <summary>cuFFT callback kinds (<c>cufftXtCallbackType</c>): load (prolog) or store (epilog), by element type.</summary>
public enum CuFftCallbackType : int
{
    /// <summary>Load single-precision complex.</summary>
    LoadComplex = 0x0,
    /// <summary>Load double-precision complex.</summary>
    LoadComplexDouble = 0x1,
    /// <summary>Load single-precision real.</summary>
    LoadReal = 0x2,
    /// <summary>Load double-precision real.</summary>
    LoadRealDouble = 0x3,
    /// <summary>Store single-precision complex.</summary>
    StoreComplex = 0x4,
    /// <summary>Store double-precision complex.</summary>
    StoreComplexDouble = 0x5,
    /// <summary>Store single-precision real.</summary>
    StoreReal = 0x6,
    /// <summary>Store double-precision real.</summary>
    StoreRealDouble = 0x7,
}

// LTO (JIT) callbacks. Signature verified against cufftXt.h (CUDA 13.2, cuFFT 12).
public static unsafe partial class CuFftNative
{
    /// <summary>
    /// Attaches an LTO-IR device callback to <paramref name="plan"/> (<c>cufftXtSetJITCallback</c>). Must be called
    /// after <see cref="Create"/> and before the plan is made. <paramref name="callerInfo"/> is the device pointer the
    /// callback receives as <c>callerInfo</c> (may be 0).
    /// </summary>
    public static void XtSetJITCallback(nint plan, string symbolName, ReadOnlySpan<byte> ltoIr, CuFftCallbackType type, nint callerInfo)
    {
        nint name = Marshal.StringToCoTaskMemUTF8(symbolName);
        try
        {
            nint info = callerInfo;
            fixed (byte* pIr = ltoIr)
            {
                Check(((delegate* unmanaged[Cdecl]<nint, nint, byte*, nuint, CuFftCallbackType, nint*, CuFftResult>)
                    NativeLibraryLoader.GetExport(LibName, "cufftXtSetJITCallback"))(
                        plan, name, pIr, (nuint)ltoIr.Length, type, &info), "cufftXtSetJITCallback");
            }
        }
        finally
        {
            Marshal.FreeCoTaskMem(name);
        }
    }
}
