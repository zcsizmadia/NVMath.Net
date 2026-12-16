// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Runtime.InteropServices;

namespace NVMathNet.Interop;

/// <summary>cuDSS status codes (<c>cudssStatus_t</c>).</summary>
public enum CuDssStatus : int
{
    /// <summary>The operation completed successfully.</summary>
    Success = 0,
    /// <summary>The library was not initialised.</summary>
    NotInitialized = 1,
    /// <summary>A memory allocation failed.</summary>
    AllocFailed = 2,
    /// <summary>An argument has an invalid value.</summary>
    InvalidValue = 3,
    /// <summary>The operation is not supported.</summary>
    NotSupported = 4,
    /// <summary>Execution on the GPU failed.</summary>
    ExecutionFailed = 5,
    /// <summary>An internal error occurred.</summary>
    InternalError = 6,
    /// <summary>Iterative refinement failed.</summary>
    IrFailed = 7,
}

/// <summary>Value types used by cuDSS (<c>cudssDataType_t</c>; same numbering as <c>cudaDataType</c>).</summary>
public enum CuDssDataType : int
{
    /// <summary>32-bit float.</summary>
    R32F = 0,
    /// <summary>64-bit float.</summary>
    R64F = 1,
    /// <summary>Complex 32-bit float.</summary>
    C32F = 4,
    /// <summary>Complex 64-bit float.</summary>
    C64F = 5,
    /// <summary>32-bit integer (index/offset type).</summary>
    R32I = 10,
    /// <summary>64-bit integer (index/offset type).</summary>
    R64I = 24,
}

/// <summary>Structure of the system matrix (<c>cudssMatrixType_t</c>).</summary>
public enum CuDssMatrixType : int
{
    /// <summary>General (non-symmetric) matrix; LU factorisation.</summary>
    General = 0,
    /// <summary>Symmetric matrix; LDL^T factorisation.</summary>
    Symmetric = 1,
    /// <summary>Hermitian matrix; LDL^H factorisation.</summary>
    Hermitian = 2,
    /// <summary>Symmetric positive definite; Cholesky factorisation.</summary>
    Spd = 3,
    /// <summary>Hermitian positive definite; Cholesky factorisation.</summary>
    Hpd = 4,
}

/// <summary>Which part of the matrix is stored (<c>cudssMatrixViewType_t</c>).</summary>
public enum CuDssMatrixView : int
{
    /// <summary>The full matrix.</summary>
    Full = 0,
    /// <summary>Only the lower triangle (symmetric/Hermitian/SPD matrices).</summary>
    Lower = 1,
    /// <summary>Only the upper triangle (symmetric/Hermitian/SPD matrices).</summary>
    Upper = 2,
}

/// <summary>Fill-reducing reordering algorithms (<c>cudssReorderingAlg_t</c>).</summary>
public enum CuDssReorderingAlg : int
{
    /// <summary>Default algorithm.</summary>
    Default = 0,
    /// <summary>Block triangular form with COLAMD.</summary>
    BtfColamd = 1,
    /// <summary>COLAMD.</summary>
    Colamd = 2,
    /// <summary>Approximate minimum degree.</summary>
    Amd = 3,
    /// <summary>Nested dissection.</summary>
    NestedDissection = 4,
    /// <summary>Natural (identity) order when no user permutation is supplied.</summary>
    None = 5,
}

/// <summary>Solver phases (<c>cudssPhase_t</c>); phases can be combined with bitwise or.</summary>
[Flags]
public enum CuDssPhase : int
{
    /// <summary>Reordering.</summary>
    Reordering = 1 << 0,
    /// <summary>Symbolic factorisation.</summary>
    SymbolicFactorization = 1 << 1,
    /// <summary>Reordering and symbolic factorisation.</summary>
    Analysis = Reordering | SymbolicFactorization,
    /// <summary>Numerical factorisation.</summary>
    Factorization = 1 << 2,
    /// <summary>Numerical refactorisation with unchanged sparsity pattern.</summary>
    Refactorization = 1 << 3,
    /// <summary>Forward/backward substitution including permutations and refinement.</summary>
    Solve = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9),
}

/// <summary>Solver configuration parameters (<c>cudssConfigParam_t</c>).</summary>
public enum CuDssConfigParam : int
{
    /// <summary>Reordering algorithm (<see cref="CuDssReorderingAlg"/>).</summary>
    ReorderingAlg = 0,
    /// <summary>Factorisation algorithm (<see cref="CuDssFactorizationAlg"/>).</summary>
    FactorizationAlg = 1,
    /// <summary>Solve algorithm (<see cref="CuDssSolveAlg"/>).</summary>
    SolveAlg = 2,
    /// <summary>Matching (static pivoting) algorithm (<see cref="CuDssMatchingAlg"/>).</summary>
    MatchingAlg = 3,
    /// <summary>Solve mode (transpose solves; only "off" is supported by cuDSS 0.8).</summary>
    SolveMode = 4,
    /// <summary>Maximum number of iterative-refinement steps (int).</summary>
    IrNSteps = 5,
    /// <summary>Iterative-refinement tolerance (double).</summary>
    IrTol = 6,
    /// <summary>Pivoting strategy (<see cref="CuDssPivotType"/>).</summary>
    PivotType = 7,
    /// <summary>Pivoting threshold (double).</summary>
    PivotThreshold = 8,
    /// <summary>Epsilon used to replace small pivots (double).</summary>
    PivotEpsilon = 9,
    /// <summary>Upper bound on the factor non-zeros (int64; COLAMD reorderings only).</summary>
    MaxLuNnz = 10,
    /// <summary>Hybrid host/device memory mode (int, 0 or 1).</summary>
    HybridMemoryMode = 11,
    /// <summary>Device memory limit for hybrid memory mode, in bytes (int64).</summary>
    HybridDeviceMemoryLimit = 12,
    /// <summary>Whether hybrid memory mode registers host memory with CUDA (int, 0 or 1).</summary>
    UseCudaRegisterMemory = 13,
    /// <summary>Host threads (int; needs a threading layer).</summary>
    HostNThreads = 14,
    /// <summary>Hybrid host/device execution mode (int, 0 or 1).</summary>
    HybridExecuteMode = 15,
    /// <summary>How the pivot epsilon is chosen (<see cref="CuDssPivotEpsilonAlg"/>).</summary>
    PivotEpsilonAlg = 16,
    /// <summary>Nested-dissection levels (int).</summary>
    NdNLevels = 17,
    /// <summary>Uniform batch size (int).</summary>
    UBatchSize = 18,
    /// <summary>Uniform batch index (int).</summary>
    UBatchIndex = 19,
    /// <summary>Whether supernodal panels are used (int, 0 or 1).</summary>
    UseSuperpanels = 20,
    /// <summary>Number of devices (int).</summary>
    DeviceCount = 21,
    /// <summary>Device indices (int array).</summary>
    DeviceIndices = 22,
    /// <summary>Schur complement mode (int).</summary>
    SchurMode = 23,
    /// <summary>Deterministic (bitwise reproducible) mode (int, 0 or 1).</summary>
    DeterministicMode = 24,
    /// <summary>Nested-dissection unbalance factor in percent (int).</summary>
    NdUbFactor = 25,
}

/// <summary>Factorisation algorithms (<c>cudssFactorizationAlg_t</c>).</summary>
public enum CuDssFactorizationAlg : int
{
    /// <summary>Library default.</summary>
    Default = 0,
    /// <summary>Multi-block algorithm.</summary>
    Multiblock = 1,
    /// <summary>General algorithm.</summary>
    General = 2,
}

/// <summary>Solve algorithms (<c>cudssSolveAlg_t</c>).</summary>
public enum CuDssSolveAlg : int
{
    /// <summary>Library default.</summary>
    Default = 0,
    /// <summary>General algorithm.</summary>
    General = 1,
}

/// <summary>Pivot epsilon selection (<c>cudssPivotEpsilonAlg_t</c>).</summary>
public enum CuDssPivotEpsilonAlg : int
{
    /// <summary>Library default.</summary>
    Default = 0,
    /// <summary>Epsilon scaled by the matrix norm.</summary>
    Scaled = 1,
    /// <summary>The epsilon value as given.</summary>
    Static = 2,
}

/// <summary>Matching (static pivoting) algorithms (<c>cudssMatchingAlg_t</c>).</summary>
public enum CuDssMatchingAlg : int
{
    /// <summary>Matching disabled.</summary>
    None = 0,
    /// <summary>Maximise the number of non-zeros on the diagonal.</summary>
    MaxDiagCount = 1,
    /// <summary>Maximise the smallest diagonal entry.</summary>
    MaxMinDiag = 2,
    /// <summary>Alternative max-min-diagonal algorithm.</summary>
    MaxMinDiagAlt = 3,
    /// <summary>Maximise the sum of the diagonal entries.</summary>
    MaxDiagSum = 4,
    /// <summary>Maximise the product of the diagonal entries (with scaling).</summary>
    MaxDiagProduct = 5,
    /// <summary>The library chooses.</summary>
    Auto = 6,
}

/// <summary>Pivoting strategies (<c>cudssPivotType_t</c>).</summary>
public enum CuDssPivotType : int
{
    /// <summary>Chosen from the algorithm and matrix type (default).</summary>
    Auto = 0,
    /// <summary>No pivoting.</summary>
    None = 1,
    /// <summary>Global column pivoting (COLAMD reorderings).</summary>
    GlobalColumn = 2,
    /// <summary>Global row pivoting (COLAMD reorderings).</summary>
    GlobalRow = 3,
    /// <summary>Diagonal pivoting (symmetric indefinite; AMD and nested dissection).</summary>
    Diagonal = 4,
    /// <summary>Local block pivoting (general; AMD and nested dissection).</summary>
    LocalBlock = 5,
    /// <summary>Bunch-Kaufman pivoting (symmetric / Hermitian indefinite). Supported from cuDSS 1.0; reserved in 0.x.</summary>
    BunchKaufman = 6,
}

/// <summary>Solver data parameters (<c>cudssDataParam_t</c>).</summary>
public enum CuDssDataParam : int
{
    /// <summary>Status of the last factorisation (int, output).</summary>
    Info = 0,
    /// <summary>Number of non-zeros in the factors (int64, output).</summary>
    LuNnz = 1,
    /// <summary>Number of pivots perturbed during factorisation (int, output).</summary>
    NPivots = 2,
    /// <summary>Inertia: numbers of positive and negative eigenvalues (int[2], output; symmetric/Hermitian indefinite).</summary>
    Inertia = 3,
    /// <summary>Minimum device memory for hybrid memory mode, in bytes (int64, output after analysis).</summary>
    HybridDeviceMemoryMin = 10,
    /// <summary>Number of iterative-refinement steps performed by the last solve (int, output).</summary>
    IrNSteps = 24,
}

/// <summary>Exception thrown for cuDSS errors.</summary>
/// <param name="code">The raw cuDSS status code.</param>
/// <param name="message">The error message.</param>
public sealed class CuDssException(int code, string message) : Exception(message)
{
    /// <summary>The raw cuDSS status code.</summary>
    public int ErrorCode { get; } = code;
}

/// <summary>
/// Raw bindings for cuDSS (sparse direct solver). Signatures verified against <c>cudss.h</c> 0.8 and 1.0: every
/// function and enum value bound here is unchanged between them (1.0 renamed <c>cudssDataType_t</c> to
/// <c>cudaDataType_t</c> with the same values). cuDSS 1.x (<c>cudss64_1.dll</c> / <c>libcudss.so.1</c>) is preferred,
/// 0.x is the fallback.
/// </summary>
public static unsafe class CuDssNative
{
    private static readonly string[] LibWindows = ["cudss64_1.dll", "cudss64_0.dll"];
    private static readonly string[] LibLinux = ["libcudss.so.1", "libcudss.so.0"];

    private static readonly Lazy<string> _libName = new(() =>
        NativeLibraryLoader.ResolveFirst(RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? LibWindows : LibLinux));

    /// <summary>The cuDSS library file that was loaded (resolved on first use).</summary>
    public static string LibraryName => _libName.Value;

    private static nint Fn(string name) => NativeLibraryLoader.GetExport(_libName.Value, name);

    /// <summary>Throws <see cref="CuDssException"/> if <paramref name="status"/> is not success.</summary>
    public static void Check(CuDssStatus status, string? context = null)
    {
        if (status == CuDssStatus.Success)
        {
            return;
        }

        string msg = $"cuDSS error {status} ({(int)status})";
        string full = context is null ? msg : $"{context}: {msg}";
        NVMathLog.Error("cuDSS", full);
        throw new CuDssException((int)status, full);
    }

    // ── Handle / stream ───────────────────────────────────────────────────────

    /// <summary>Creates a cuDSS library handle.</summary>
    public static nint Create()
    {
        nint h;
        Check(((delegate* unmanaged[Cdecl]<nint*, CuDssStatus>)Fn("cudssCreate"))(&h), "cudssCreate");
        return h;
    }

    /// <summary>Destroys a cuDSS library handle.</summary>
    public static void Destroy(nint handle) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuDssStatus>)Fn("cudssDestroy"))(handle), "cudssDestroy");

    /// <summary>Associates a CUDA stream with the handle.</summary>
    public static void SetStream(nint handle, nint stream) =>
        Check(((delegate* unmanaged[Cdecl]<nint, nint, CuDssStatus>)Fn("cudssSetStream"))(handle, stream), "cudssSetStream");

    // ── Config / data ─────────────────────────────────────────────────────────

    /// <summary>Creates a solver configuration object.</summary>
    public static nint ConfigCreate()
    {
        nint c;
        Check(((delegate* unmanaged[Cdecl]<nint*, CuDssStatus>)Fn("cudssConfigCreate"))(&c), "cudssConfigCreate");
        return c;
    }

    /// <summary>Destroys a solver configuration object.</summary>
    public static void ConfigDestroy(nint config) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuDssStatus>)Fn("cudssConfigDestroy"))(config), "cudssConfigDestroy");

    /// <summary>Sets a configuration parameter.</summary>
    public static void ConfigSet(nint config, CuDssConfigParam param, void* value, nuint size) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuDssConfigParam, void*, nuint, CuDssStatus>)Fn("cudssConfigSet"))(
            config, param, value, size), "cudssConfigSet");

    /// <summary>Reads a configuration parameter; returns the number of bytes written.</summary>
    public static nuint ConfigGet(nint config, CuDssConfigParam param, void* value, nuint size)
    {
        nuint written;
        Check(((delegate* unmanaged[Cdecl]<nint, CuDssConfigParam, void*, nuint, nuint*, CuDssStatus>)Fn("cudssConfigGet"))(
            config, param, value, size, &written), "cudssConfigGet");
        return written;
    }

    /// <summary>Creates a solver data object (holds the factors).</summary>
    public static nint DataCreate(nint handle)
    {
        nint d;
        Check(((delegate* unmanaged[Cdecl]<nint, nint*, CuDssStatus>)Fn("cudssDataCreate"))(handle, &d), "cudssDataCreate");
        return d;
    }

    /// <summary>Destroys a solver data object.</summary>
    public static void DataDestroy(nint handle, nint data) =>
        Check(((delegate* unmanaged[Cdecl]<nint, nint, CuDssStatus>)Fn("cudssDataDestroy"))(handle, data), "cudssDataDestroy");

    /// <summary>Reads a solver data parameter.</summary>
    public static void DataGet(nint handle, nint data, CuDssDataParam param, void* value, nuint size)
    {
        nuint written;
        Check(((delegate* unmanaged[Cdecl]<nint, nint, CuDssDataParam, void*, nuint, nuint*, CuDssStatus>)Fn("cudssDataGet"))(
            handle, data, param, value, size, &written), "cudssDataGet");
    }

    // ── Matrices ──────────────────────────────────────────────────────────────

    /// <summary>Creates a dense matrix descriptor (column-major).</summary>
    public static nint MatrixCreateDn(long rows, long cols, long ld, void* values, CuDssDataType valueType)
    {
        nint m;
        Check(((delegate* unmanaged[Cdecl]<nint*, long, long, long, void*, CuDssDataType, int, CuDssStatus>)Fn("cudssMatrixCreateDn"))(
            &m, rows, cols, ld, values, valueType, 0 /* CUDSS_LAYOUT_COL_MAJOR */), "cudssMatrixCreateDn");
        return m;
    }

    /// <summary>Creates a CSR sparse matrix descriptor with 32-bit indices and zero-based indexing.</summary>
    /// <param name="rows">Number of rows.</param>
    /// <param name="cols">Number of columns.</param>
    /// <param name="nnz">Number of stored entries.</param>
    /// <param name="rowOffsets">Device pointer to <c>rows+1</c> row offsets.</param>
    /// <param name="colIndices">Device pointer to <c>nnz</c> column indices (sorted within each row).</param>
    /// <param name="values">Device pointer to <c>nnz</c> values.</param>
    /// <param name="valueType">Value type.</param>
    /// <param name="mtype">Matrix structure.</param>
    /// <param name="mview">Stored triangle.</param>
    public static nint MatrixCreateCsr(
        long rows, long cols, long nnz, void* rowOffsets, void* colIndices, void* values,
        CuDssDataType valueType, CuDssMatrixType mtype, CuDssMatrixView mview)
    {
        nint m;
        Check(((delegate* unmanaged[Cdecl]<nint*, long, long, long, void*, void*, void*, void*, CuDssDataType, CuDssDataType, CuDssDataType, CuDssMatrixType, CuDssMatrixView, int, CuDssStatus>)Fn("cudssMatrixCreateCsr"))(
            &m, rows, cols, nnz, rowOffsets, null /* rowEnd: rowOffsets[i+1] */, colIndices, values,
            CuDssDataType.R32I, CuDssDataType.R32I, valueType, mtype, mview, 0 /* CUDSS_BASE_ZERO */), "cudssMatrixCreateCsr");
        return m;
    }

    /// <summary>Rebinds the values array of a matrix (same sparsity pattern).</summary>
    public static void MatrixSetValues(nint matrix, void* values) =>
        Check(((delegate* unmanaged[Cdecl]<nint, void*, CuDssStatus>)Fn("cudssMatrixSetValues"))(matrix, values), "cudssMatrixSetValues");

    /// <summary>Destroys a matrix descriptor.</summary>
    public static void MatrixDestroy(nint matrix) =>
        Check(((delegate* unmanaged[Cdecl]<nint, CuDssStatus>)Fn("cudssMatrixDestroy"))(matrix), "cudssMatrixDestroy");

    // ── Execute ───────────────────────────────────────────────────────────────

    /// <summary>Runs one or more solver phases.</summary>
    public static void Execute(nint handle, CuDssPhase phase, nint config, nint data, nint matrix, nint solution, nint rhs) =>
        Check(((delegate* unmanaged[Cdecl]<nint, int, nint, nint, nint, nint, nint, CuDssStatus>)Fn("cudssExecute"))(
            handle, (int)phase, config, data, matrix, solution, rhs), "cudssExecute");
}
