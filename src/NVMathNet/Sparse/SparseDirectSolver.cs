// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;

using NVMathNet.Interop;

namespace NVMathNet.Sparse;

/// <summary>Structure of the system matrix; selects the factorisation cuDSS uses.</summary>
public enum SparseMatrixStructure
{
    /// <summary>General (non-symmetric) matrix: LU factorisation.</summary>
    General = 0,
    /// <summary>Symmetric matrix: LDL^T factorisation.</summary>
    Symmetric = 1,
    /// <summary>Symmetric positive-definite matrix: Cholesky factorisation.</summary>
    SymmetricPositiveDefinite = 3,
    /// <summary>Hermitian matrix (complex element types): LDL^H factorisation.</summary>
    Hermitian = 2,
    /// <summary>Hermitian positive-definite matrix (complex element types): Cholesky factorisation.</summary>
    HermitianPositiveDefinite = 4,
}

/// <summary>Which part of the matrix is stored in the CSR arrays.</summary>
public enum SparseMatrixView
{
    /// <summary>The full matrix.</summary>
    Full = 0,
    /// <summary>Only the lower triangle (symmetric and SPD matrices).</summary>
    Lower = 1,
    /// <summary>Only the upper triangle (symmetric and SPD matrices).</summary>
    Upper = 2,
}

/// <summary>Options for <see cref="SparseDirectSolver{T}"/>.</summary>
public sealed class DirectSolverOptions
{
    /// <summary>Structure of the matrix. Default: <see cref="SparseMatrixStructure.General"/>.</summary>
    public SparseMatrixStructure Structure { get; set; } = SparseMatrixStructure.General;

    /// <summary>Stored triangle. Default: <see cref="SparseMatrixView.Full"/>.</summary>
    public SparseMatrixView View { get; set; } = SparseMatrixView.Full;

    /// <summary>Fill-reducing reordering algorithm. Default: library default.</summary>
    public CuDssReorderingAlg Reordering { get; set; } = CuDssReorderingAlg.Default;

    /// <summary>Maximum iterative-refinement steps after the solve; 0 (default) disables refinement.</summary>
    public int RefinementSteps { get; set; }

    /// <summary>Iterative-refinement tolerance; <c>null</c> (default) keeps the library default.</summary>
    public double? RefinementTolerance { get; set; }

    /// <summary>Factorisation algorithm. Default: library default.</summary>
    public CuDssFactorizationAlg FactorizationAlgorithm { get; set; } = CuDssFactorizationAlg.Default;

    /// <summary>Solve algorithm. Default: library default.</summary>
    public CuDssSolveAlg SolveAlgorithm { get; set; } = CuDssSolveAlg.Default;

    /// <summary>
    /// Matching (static pivoting) algorithm; <c>null</c> (default) keeps the library default (no matching in cuDSS 0.x,
    /// <see cref="CuDssMatchingAlg.Auto"/> in cuDSS 1.0).
    /// </summary>
    public CuDssMatchingAlg? MatchingAlgorithm { get; set; }

    /// <summary>Pivoting strategy. Default: <see cref="CuDssPivotType.Auto"/>.</summary>
    public CuDssPivotType PivotType { get; set; } = CuDssPivotType.Auto;

    /// <summary>Pivoting threshold; <c>null</c> (default) keeps the library default.</summary>
    public double? PivotThreshold { get; set; }

    /// <summary>Value that replaces too-small pivots; <c>null</c> (default) keeps the library default.</summary>
    public double? PivotEpsilon { get; set; }

    /// <summary>
    /// How tiny or zero pivots are perturbed. Default: the library default, which changed in cuDSS 1.0: a zero pivot
    /// of a singular general matrix is no longer perturbed, so the solution contains NaN instead of huge values. Set
    /// <see cref="CuDssPivotEpsilonAlg.Scaled"/> for the cuDSS 0.x behaviour, where
    /// <see cref="SparseDirectSolver{T}.PerturbedPivots"/> counts the perturbed pivots.
    /// </summary>
    public CuDssPivotEpsilonAlg PivotEpsilonAlgorithm { get; set; } = CuDssPivotEpsilonAlg.Default;

    /// <summary>
    /// Keep the factors in host memory and stream them to the device (hybrid memory mode), for systems whose factors
    /// do not fit in device memory. Default: <c>false</c>. See <see cref="SparseDirectSolver{T}.HybridDeviceMemoryMin"/>.
    /// </summary>
    public bool HybridMemoryMode { get; set; }

    /// <summary>Device memory, in bytes, that hybrid memory mode may use; <c>null</c> (default) lets cuDSS decide.</summary>
    public long? HybridDeviceMemoryLimit { get; set; }

    /// <summary>Run parts of the factorisation and solve on the host (hybrid execute mode). Default: <c>false</c>.</summary>
    public bool HybridExecuteMode { get; set; }

    /// <summary>Bitwise-reproducible results across runs, possibly slower. Default: <c>false</c>.</summary>
    public bool DeterministicMode { get; set; }

    /// <summary>Number of nested-dissection levels; <c>null</c> (default) keeps the library default.</summary>
    public int? NestedDissectionLevels { get; set; }
}

/// <summary>
/// Sparse direct solver for <c>A·X = B</c> backed by NVIDIA cuDSS. Mirrors the staged workflow of
/// nvmath-python's <c>DirectSolver</c>:
/// <list type="number">
///   <item><description><see cref="Analyze"/> — reordering and symbolic factorisation (depends only on the sparsity pattern).</description></item>
///   <item><description><see cref="Factorize"/> — numerical factorisation.</description></item>
///   <item><description><see cref="Solve(DeviceBuffer{T}, DeviceBuffer{T}, int)"/> — forward/backward substitution; call repeatedly for new right-hand sides.</description></item>
///   <item><description>Change the values of A in place and call <see cref="Refactorize"/> to reuse the analysis.</description></item>
/// </list>
/// Requires the cuDSS runtime library on the library path: cuDSS 1.x (<c>cudss64_1.dll</c> / <c>libcudss.so.1</c>)
/// is used when present, otherwise 0.x (<c>cudss64_0.dll</c> / <c>libcudss.so.0</c>).
/// The CSR matrix must have sorted column indices and must outlive this solver.
/// </summary>
/// <typeparam name="T"><see cref="float"/>, <see cref="double"/> or <see cref="System.Numerics.Complex"/> (double-precision complex; use the Hermitian structures for Hermitian matrices).</typeparam>
public sealed class SparseDirectSolver<T> : IDisposable where T : unmanaged, INumberBase<T>
{
    private readonly CsrMatrix<T> _matrix;
    private readonly CudaStream _stream;
    private readonly bool _streamOwned;
    private readonly CuDssDataType _valueType;
    private nint _handle;
    private nint _config;
    private nint _data;
    private nint _matrixDesc;
    private bool _analyzed;
    private bool _factorized;
    private bool _valuesChanged;
    private bool _disposed;

    /// <summary>Creates a solver for <paramref name="matrix"/>.</summary>
    /// <param name="matrix">Square CSR matrix; must outlive the solver.</param>
    /// <param name="options">Solver options; <c>null</c> uses defaults.</param>
    /// <param name="stream">Optional CUDA stream; a private stream is created if <c>null</c>.</param>
    public unsafe SparseDirectSolver(CsrMatrix<T> matrix, DirectSolverOptions? options = null, CudaStream? stream = null)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (matrix.Rows != matrix.Cols)
        {
            throw new ArgumentException("The direct solver requires a square matrix.", nameof(matrix));
        }

        _valueType = typeof(T) == typeof(float) ? CuDssDataType.R32F
            : typeof(T) == typeof(double) ? CuDssDataType.R64F
            : typeof(T) == typeof(System.Numerics.Complex) ? CuDssDataType.C64F
            : throw new NotSupportedException($"Element type {typeof(T)} is not supported; use float, double or System.Numerics.Complex.");

        options ??= new DirectSolverOptions();
        _matrix = matrix;
        _streamOwned = stream is null;
        _stream = stream ?? new CudaStream();

        try
        {
            _handle = CuDssNative.Create();
            CuDssNative.SetStream(_handle, _stream.Handle);
            _config = CuDssNative.ConfigCreate();
            _data = CuDssNative.DataCreate(_handle);

            ApplyOptions(_config, options);

            _matrixDesc = CuDssNative.MatrixCreateCsr(
                matrix.Rows, matrix.Cols, matrix.NNZ,
                matrix.RowOffsets.Pointer, matrix.ColIndices.Pointer, matrix.Values.Pointer,
                _valueType, (CuDssMatrixType)(int)options.Structure, (CuDssMatrixView)(int)options.View);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    // Only parameters that differ from the library defaults are set, so cuDSS keeps its own choices otherwise.
    // cudssConfigSet checks the value size, so a wrong type fails loudly instead of being misread.
    private static unsafe void ApplyOptions(nint config, DirectSolverOptions o)
    {
        void SetInt(CuDssConfigParam p, int v) => CuDssNative.ConfigSet(config, p, &v, sizeof(int));
        void SetDouble(CuDssConfigParam p, double v) => CuDssNative.ConfigSet(config, p, &v, sizeof(double));
        void SetLong(CuDssConfigParam p, long v) => CuDssNative.ConfigSet(config, p, &v, sizeof(long));

        SetInt(CuDssConfigParam.ReorderingAlg, (int)o.Reordering);
        if (o.RefinementSteps < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(o.RefinementSteps), "Must not be negative.");
        }

        if (o.RefinementSteps > 0)
        {
            SetInt(CuDssConfigParam.IrNSteps, o.RefinementSteps);
        }

        if (o.RefinementTolerance is { } tol)
        {
            SetDouble(CuDssConfigParam.IrTol, tol);
        }

        if (o.FactorizationAlgorithm != CuDssFactorizationAlg.Default)
        {
            SetInt(CuDssConfigParam.FactorizationAlg, (int)o.FactorizationAlgorithm);
        }

        if (o.SolveAlgorithm != CuDssSolveAlg.Default)
        {
            SetInt(CuDssConfigParam.SolveAlg, (int)o.SolveAlgorithm);
        }

        if (o.MatchingAlgorithm is { } matching)
        {
            SetInt(CuDssConfigParam.MatchingAlg, (int)matching);
        }

        if (o.PivotType != CuDssPivotType.Auto)
        {
            SetInt(CuDssConfigParam.PivotType, (int)o.PivotType);
        }

        if (o.PivotThreshold is { } threshold)
        {
            SetDouble(CuDssConfigParam.PivotThreshold, threshold);
        }

        if (o.PivotEpsilon is { } epsilon)
        {
            SetDouble(CuDssConfigParam.PivotEpsilon, epsilon);
        }

        if (o.PivotEpsilonAlgorithm != CuDssPivotEpsilonAlg.Default)
        {
            SetInt(CuDssConfigParam.PivotEpsilonAlg, (int)o.PivotEpsilonAlgorithm);
        }

        if (o.HybridMemoryMode)
        {
            SetInt(CuDssConfigParam.HybridMemoryMode, 1);
        }

        if (o.HybridDeviceMemoryLimit is { } limit)
        {
            SetLong(CuDssConfigParam.HybridDeviceMemoryLimit, limit);
        }

        if (o.HybridExecuteMode)
        {
            SetInt(CuDssConfigParam.HybridExecuteMode, 1);
        }

        if (o.DeterministicMode)
        {
            SetInt(CuDssConfigParam.DeterministicMode, 1);
        }

        if (o.NestedDissectionLevels is { } levels)
        {
            SetInt(CuDssConfigParam.NdNLevels, levels);
        }
    }

    /// <summary>
    /// Reordering and symbolic factorisation. Depends only on the sparsity pattern, so it is done
    /// once even if the values change.
    /// </summary>
    public void Analyze()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _analyzed = false;
        _factorized = false;
        RunPhase(CuDssPhase.Analysis);
        NVMathLog.Debug("cuDSS", () => $"Analysis done for {_matrix.Rows}x{_matrix.Cols} matrix with {_matrix.NNZ} non-zeros.");
        _analyzed = true;
        _factorized = false;
    }

    /// <summary>
    /// Numerical factorisation. Runs <see cref="Analyze"/> first if it has not been done.
    /// Throws <see cref="InvalidOperationException"/> if cuDSS reports a failure (for example a
    /// singular matrix).
    /// </summary>
    public void Factorize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_analyzed)
        {
            Analyze();
        }

        _factorized = false; // stays false if the phase fails, so a later Solve cannot use stale factors
        RunPhase(CuDssPhase.Factorization);
        CheckInfo("factorization");
        NVMathLog.Debug("cuDSS", () => $"Factorization done: {FactorNonZeros} non-zeros in the factors, {PerturbedPivots} perturbed pivot(s).");
        _factorized = true;
        _valuesChanged = false;
    }

    /// <summary>
    /// Re-factorises after the values of the matrix changed in place (same sparsity pattern),
    /// reusing the analysis.
    /// </summary>
    public void Refactorize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_factorized)
        {
            Factorize();
            return;
        }

        _factorized = false; // a failed refactorization leaves unusable factors
        RunPhase(CuDssPhase.Refactorization);
        CheckInfo("refactorization");
        _factorized = true;
        _valuesChanged = false;
    }

    /// <summary>
    /// Points the solver at a different values array (same sparsity pattern). <see cref="Solve(DeviceBuffer{T}, DeviceBuffer{T}, int)"/> refactorises
    /// automatically afterwards; call <see cref="Refactorize"/> explicitly to do it earlier.
    /// </summary>
    public unsafe void SetValues(DeviceBuffer<T> values)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(values);
        if (values.Length < _matrix.NNZ)
        {
            throw new ArgumentException("Values buffer is smaller than the number of non-zeros.", nameof(values));
        }

        CuDssNative.MatrixSetValues(_matrixDesc, values.Pointer);
        _valuesChanged = true;
    }

    /// <summary>
    /// Solves <c>A·X = B</c>. Runs <see cref="Factorize"/> first if it has not been done.
    /// </summary>
    /// <param name="b">Right-hand sides, column-major <c>n × nrhs</c> (leading dimension n).</param>
    /// <param name="x">Solution, column-major <c>n × nrhs</c>; must not alias <paramref name="b"/>.</param>
    /// <param name="nrhs">Number of right-hand sides.</param>
    public void Solve(DeviceBuffer<T> b, DeviceBuffer<T> x, int nrhs = 1) => Solve(b, x, nrhs, _matrix.Rows, _matrix.Rows);

    /// <summary>
    /// Solves <c>A·X = B</c> for right-hand sides stored with padding between columns, like nvmath-python 1.1's
    /// batched RHS with padding. Column <c>j</c> of B starts at element <c>j·ldb</c> and column <c>j</c> of X at
    /// <c>j·ldx</c>; the padding elements are neither read nor written. Runs <see cref="Factorize"/> first if it has
    /// not been done.
    /// </summary>
    /// <param name="b">Right-hand sides, column-major <c>n × nrhs</c> with leading dimension <paramref name="ldb"/>.</param>
    /// <param name="x">Solution, column-major <c>n × nrhs</c> with leading dimension <paramref name="ldx"/>; must not alias <paramref name="b"/>.</param>
    /// <param name="nrhs">Number of right-hand sides.</param>
    /// <param name="ldb">Leading dimension of B (distance between columns, in elements); at least n.</param>
    /// <param name="ldx">Leading dimension of X (distance between columns, in elements); at least n.</param>
    public unsafe void Solve(DeviceBuffer<T> b, DeviceBuffer<T> x, int nrhs, long ldb, long ldx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentOutOfRangeException.ThrowIfLessThan(nrhs, 1);
        long n = _matrix.Rows;
        ArgumentOutOfRangeException.ThrowIfLessThan(ldb, n);
        ArgumentOutOfRangeException.ThrowIfLessThan(ldx, n);
        long needB = (ldb * (nrhs - 1)) + n;
        long needX = (ldx * (nrhs - 1)) + n;
        if (b.Length < needB)
        {
            throw new ArgumentException($"B must hold at least {needB} elements (ldb·(nrhs−1) + n).", nameof(b));
        }

        if (x.Length < needX)
        {
            throw new ArgumentException($"X must hold at least {needX} elements (ldx·(nrhs−1) + n).", nameof(x));
        }

        if (!_factorized)
        {
            Factorize();
        }
        else if (_valuesChanged)
        {
            Refactorize();
        }

        nint bDesc = 0, xDesc = 0;
        try
        {
            bDesc = CuDssNative.MatrixCreateDn(n, nrhs, ldb, b.Pointer, _valueType);
            xDesc = CuDssNative.MatrixCreateDn(n, nrhs, ldx, x.Pointer, _valueType);
            CuDssNative.Execute(_handle, CuDssPhase.Solve, _config, _data, _matrixDesc, xDesc, bDesc);
            _stream.Synchronize();
        }
        finally
        {
            if (bDesc != 0)
            {
                CuDssNative.MatrixDestroy(bDesc);
            }

            if (xDesc != 0)
            {
                CuDssNative.MatrixDestroy(xDesc);
            }
        }
    }

    /// <summary>Asynchronous version of <see cref="Analyze"/> (runs on the thread pool).</summary>
    public Task AnalyzeAsync(CancellationToken ct = default) => Task.Run(Analyze, ct);

    /// <summary>Asynchronous version of <see cref="Factorize"/> (runs on the thread pool).</summary>
    public Task FactorizeAsync(CancellationToken ct = default) => Task.Run(Factorize, ct);

    /// <summary>Asynchronous version of <see cref="Refactorize"/> (runs on the thread pool).</summary>
    public Task RefactorizeAsync(CancellationToken ct = default) => Task.Run(Refactorize, ct);

    /// <summary>Asynchronous version of <see cref="Solve(DeviceBuffer{T}, DeviceBuffer{T}, int)"/> (runs on the thread pool).</summary>
    public Task SolveAsync(DeviceBuffer<T> b, DeviceBuffer<T> x, int nrhs = 1, CancellationToken ct = default) =>
        Task.Run(() => Solve(b, x, nrhs), ct);

    /// <summary>Asynchronous version of <see cref="Solve(DeviceBuffer{T}, DeviceBuffer{T}, int, long, long)"/> (runs on the thread pool).</summary>
    public Task SolveAsync(DeviceBuffer<T> b, DeviceBuffer<T> x, int nrhs, long ldb, long ldx, CancellationToken ct = default) =>
        Task.Run(() => Solve(b, x, nrhs, ldb, ldx), ct);

    /// <summary>Number of non-zeros in the factors; available after <see cref="Factorize"/>.</summary>
    public unsafe long FactorNonZeros
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            long nnz = 0;
            CuDssNative.DataGet(_handle, _data, CuDssDataParam.LuNnz, &nnz, sizeof(long));
            return nnz;
        }
    }

    /// <summary>Number of pivots cuDSS perturbed during the last factorisation.</summary>
    public unsafe int PerturbedPivots
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int count = 0;
            CuDssNative.DataGet(_handle, _data, CuDssDataParam.NPivots, &count, sizeof(int));
            return count;
        }
    }

    /// <summary>
    /// Numbers of positive and negative eigenvalues of A, for symmetric or Hermitian indefinite matrices; available
    /// after <see cref="Factorize"/>.
    /// </summary>
    public unsafe (int Positive, int Negative) Inertia
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int* inertia = stackalloc int[2];
            CuDssNative.DataGet(_handle, _data, CuDssDataParam.Inertia, inertia, 2 * sizeof(int));
            return (inertia[0], inertia[1]);
        }
    }

    /// <summary>Number of iterative-refinement steps the last <see cref="Solve(DeviceBuffer{T}, DeviceBuffer{T}, int)"/> performed.</summary>
    public unsafe int RefinementStepsPerformed
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int steps = 0;
            CuDssNative.DataGet(_handle, _data, CuDssDataParam.IrNSteps, &steps, sizeof(int));
            return steps;
        }
    }

    /// <summary>
    /// Minimum device memory, in bytes, that <see cref="DirectSolverOptions.HybridMemoryMode"/> needs; available after
    /// <see cref="Analyze"/> when hybrid memory mode is on.
    /// </summary>
    public unsafe long HybridDeviceMemoryMin
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            long bytes = 0;
            CuDssNative.DataGet(_handle, _data, CuDssDataParam.HybridDeviceMemoryMin, &bytes, sizeof(long));
            return bytes;
        }
    }

    private void RunPhase(CuDssPhase phase)
    {
        // The dense arguments are unused by the analysis and factorisation phases.
        CuDssNative.Execute(_handle, phase, _config, _data, _matrixDesc, 0, 0);
        _stream.Synchronize();
    }

    private unsafe void CheckInfo(string what)
    {
        int info = 0;
        CuDssNative.DataGet(_handle, _data, CuDssDataParam.Info, &info, sizeof(int));
        if (info != 0)
        {
            throw new InvalidOperationException($"cuDSS {what} failed with info = {info} (the matrix may be singular).");
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_matrixDesc != 0)
        {
            CuDssNative.MatrixDestroy(_matrixDesc);
            _matrixDesc = 0;
        }

        if (_data != 0)
        {
            CuDssNative.DataDestroy(_handle, _data);
            _data = 0;
        }

        if (_config != 0)
        {
            CuDssNative.ConfigDestroy(_config);
            _config = 0;
        }

        if (_handle != 0)
        {
            CuDssNative.Destroy(_handle);
            _handle = 0;
        }

        if (_streamOwned)
        {
            _stream.Dispose();
        }
    }
}
