// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;

namespace NVMathNet.Interop;

// Cholesky solve (potrs). Signatures verified against cusolverDn.h (CUDA 13.2).
public static unsafe partial class CuSolverNative
{
    /// <summary>Solves A·X = B with the Cholesky factor from <c>Spotrf</c>; B is overwritten with X.</summary>
    public static void Spotrs(nint handle, CuBlasFillMode uplo, int n, int nrhs, float* A, int lda, float* B, int ldb, int* devInfo) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, int, int, float*, int, float*, int, int*, CuSolverStatus>)Fn("cusolverDnSpotrs"))(
            handle, uplo, n, nrhs, A, lda, B, ldb, devInfo), "cusolverDnSpotrs");

    /// <summary>Solves A·X = B with the Cholesky factor from <c>Dpotrf</c>; B is overwritten with X.</summary>
    public static void Dpotrs(nint handle, CuBlasFillMode uplo, int n, int nrhs, double* A, int lda, double* B, int ldb, int* devInfo) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, int, int, double*, int, double*, int, int*, CuSolverStatus>)Fn("cusolverDnDpotrs"))(
            handle, uplo, n, nrhs, A, lda, B, ldb, devInfo), "cusolverDnDpotrs");

    /// <summary>Solves A·X = B with the Cholesky factor from <c>Zpotrf</c>; B is overwritten with X.</summary>
    public static void Zpotrs(nint handle, CuBlasFillMode uplo, int n, int nrhs, Complex* A, int lda, Complex* B, int ldb, int* devInfo) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, int, int, Complex*, int, Complex*, int, int*, CuSolverStatus>)Fn("cusolverDnZpotrs"))(
            handle, uplo, n, nrhs, A, lda, B, ldb, devInfo), "cusolverDnZpotrs");
}
