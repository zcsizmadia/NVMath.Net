// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;

namespace NVMathNet.Interop;

// Symmetric indefinite (Bunch-Kaufman) factorisation and solve: sytrf / Xsytrs.
// Signatures verified against cusolverDn.h (CUDA 13.2).
public static unsafe partial class CuSolverNative
{
    /// <summary>Queries the workspace size (in elements) for single-precision <c>sytrf</c>.</summary>
    public static int SsytrfBufferSize(nint handle, int n, float* A, int lda)
    {
        int lwork;
        Check(((delegate* unmanaged[Cdecl]<nint, int, float*, int, int*, CuSolverStatus>)Fn("cusolverDnSsytrf_bufferSize"))(
            handle, n, A, lda, &lwork), "cusolverDnSsytrf_bufferSize");
        return lwork;
    }

    /// <summary>Queries the workspace size (in elements) for double-precision <c>sytrf</c>.</summary>
    public static int DsytrfBufferSize(nint handle, int n, double* A, int lda)
    {
        int lwork;
        Check(((delegate* unmanaged[Cdecl]<nint, int, double*, int, int*, CuSolverStatus>)Fn("cusolverDnDsytrf_bufferSize"))(
            handle, n, A, lda, &lwork), "cusolverDnDsytrf_bufferSize");
        return lwork;
    }

    /// <summary>Queries the workspace size (in elements) for double-complex <c>sytrf</c>.</summary>
    public static int ZsytrfBufferSize(nint handle, int n, Complex* A, int lda)
    {
        int lwork;
        Check(((delegate* unmanaged[Cdecl]<nint, int, Complex*, int, int*, CuSolverStatus>)Fn("cusolverDnZsytrf_bufferSize"))(
            handle, n, A, lda, &lwork), "cusolverDnZsytrf_bufferSize");
        return lwork;
    }

    /// <summary>Bunch-Kaufman factorisation <c>A = L·D·Lᵀ</c> (or <c>U·D·Uᵀ</c>) of a real symmetric matrix.</summary>
    public static void Ssytrf(nint handle, CuBlasFillMode uplo, int n, float* A, int lda, int* ipiv, float* work, int lwork, int* info) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, int, float*, int, int*, float*, int, int*, CuSolverStatus>)Fn("cusolverDnSsytrf"))(
            handle, uplo, n, A, lda, ipiv, work, lwork, info), "cusolverDnSsytrf");

    /// <summary>Bunch-Kaufman factorisation <c>A = L·D·Lᵀ</c> (or <c>U·D·Uᵀ</c>) of a real symmetric matrix.</summary>
    public static void Dsytrf(nint handle, CuBlasFillMode uplo, int n, double* A, int lda, int* ipiv, double* work, int lwork, int* info) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, int, double*, int, int*, double*, int, int*, CuSolverStatus>)Fn("cusolverDnDsytrf"))(
            handle, uplo, n, A, lda, ipiv, work, lwork, info), "cusolverDnDsytrf");

    /// <summary>
    /// Bunch-Kaufman factorisation <c>A = L·D·Lᵀ</c> (or <c>U·D·Uᵀ</c>) of a complex <b>symmetric</b> (not Hermitian)
    /// matrix.
    /// </summary>
    public static void Zsytrf(nint handle, CuBlasFillMode uplo, int n, Complex* A, int lda, int* ipiv, Complex* work, int lwork, int* info) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, int, Complex*, int, int*, Complex*, int, int*, CuSolverStatus>)Fn("cusolverDnZsytrf"))(
            handle, uplo, n, A, lda, ipiv, work, lwork, info), "cusolverDnZsytrf");

    /// <summary>Queries the device and host workspace sizes (in bytes) for <c>Xsytrs</c>.</summary>
    public static (nuint DeviceBytes, nuint HostBytes) XsytrsBufferSize(
        nint handle, CuBlasFillMode uplo, long n, long nrhs, CudaDataType dataTypeA, void* A, long lda, long* ipiv,
        CudaDataType dataTypeB, void* B, long ldb)
    {
        nuint device, host;
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, long, long, CudaDataType, void*, long, long*, CudaDataType, void*, long, nuint*, nuint*, CuSolverStatus>)Fn("cusolverDnXsytrs_bufferSize"))(
            handle, uplo, n, nrhs, dataTypeA, A, lda, ipiv, dataTypeB, B, ldb, &device, &host), "cusolverDnXsytrs_bufferSize");
        return (device, host);
    }

    /// <summary>
    /// Solves <c>A·X = B</c> with the factorisation from <c>sytrf</c>; B is overwritten with X. <paramref name="ipiv"/>
    /// holds the <c>sytrf</c> pivots widened to 64-bit.
    /// </summary>
    public static void Xsytrs(
        nint handle, CuBlasFillMode uplo, long n, long nrhs, CudaDataType dataTypeA, void* A, long lda, long* ipiv,
        CudaDataType dataTypeB, void* B, long ldb, void* bufferOnDevice, nuint deviceBytes, void* bufferOnHost, nuint hostBytes, int* info) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuBlasFillMode, long, long, CudaDataType, void*, long, long*, CudaDataType, void*, long, void*, nuint, void*, nuint, int*, CuSolverStatus>)Fn("cusolverDnXsytrs"))(
            handle, uplo, n, nrhs, dataTypeA, A, lda, ipiv, dataTypeB, B, ldb, bufferOnDevice, deviceBytes, bufferOnHost, hostBytes, info), "cusolverDnXsytrs");
}
