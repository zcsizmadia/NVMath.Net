// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

namespace NVMathNet.Interop;

// cuBLASLt algorithm validation and version query. Signatures verified against cublasLt.h (CUDA 13.2).
public static unsafe partial class CuBlasNative
{
    private static nint LtFn(string name) => NativeLibraryLoader.GetExport(LibLtName, name);

    /// <summary>
    /// Checks that <paramref name="algo"/> (a 64-byte <c>cublasLtMatmulAlgo_t</c>) can run the operation described
    /// by the descriptors and fills <paramref name="result"/> (a <c>cublasLtMatmulHeuristicResult_t</c> of
    /// <see cref="HeuristicResultSize"/> bytes) with its workspace requirement.
    /// </summary>
    /// <exception cref="CuBlasException">The algorithm is invalid or not supported for this operation.</exception>
    public static void MatmulAlgoCheck(
        nint ltHandle, nint opDesc, nint aDesc, nint bDesc, nint cDesc, nint dDesc,
        ReadOnlySpan<byte> algo, Span<byte> result)
    {
        if (algo.Length < 64 || result.Length < HeuristicResultSize)
        {
            throw new ArgumentException("The algorithm needs 64 bytes and the result buffer HeuristicResultSize bytes.");
        }

        fixed (byte* pAlgo = algo)
        fixed (byte* pResult = result)
        {
            Check(((delegate* unmanaged[Cdecl]<nint, nint, nint, nint, nint, nint, byte*, byte*, CuBlasStatus>)LtFn("cublasLtMatmulAlgoCheck"))(
                ltHandle, opDesc, aDesc, bDesc, cDesc, dDesc, pAlgo, pResult), "cublasLtMatmulAlgoCheck");
        }
    }

    /// <summary>Returns the cuBLASLt library version (<c>cublasLtGetVersion</c>), e.g. 130200 for 13.2.0.</summary>
    public static long LtGetVersion() =>
        (long)((delegate* unmanaged[Cdecl]<nuint>)LtFn("cublasLtGetVersion"))();
}
