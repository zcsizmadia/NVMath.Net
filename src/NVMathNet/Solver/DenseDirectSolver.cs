// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;
using System.Runtime.InteropServices;
using NVMathNet.Interop;

namespace NVMathNet.Solver;

/// <summary>
/// Which factorisation <see cref="DenseDirectSolver{T}"/> uses. Mirrors the factorisation choice nvmath-python 1.1
/// makes from the <c>qualifiers</c> of <c>nvmath.linalg.DirectSolver</c>.
/// </summary>
public enum DenseMatrixStructure
{
    /// <summary>General square matrix: LU factorisation with partial pivoting (<c>getrf</c> / <c>getrs</c>).</summary>
    General = 0,

    /// <summary>
    /// Symmetric (real) or Hermitian (complex) positive-definite matrix: Cholesky factorisation
    /// (<c>potrf</c> / <c>potrs</c>). Only the triangle selected by <see cref="DenseDirectSolver{T}.Upper"/> is read.
    /// </summary>
    PositiveDefinite = 1,

    /// <summary>
    /// Symmetric matrix that is not known to be positive definite: Bunch-Kaufman <c>L·D·Lᵀ</c> factorisation with
    /// symmetric pivoting (<c>sytrf</c> / <c>sytrs</c>). For <see cref="Complex"/> the matrix must be complex
    /// <b>symmetric</b> (<c>Aᵀ = A</c>), not Hermitian; cuSOLVER has no Hermitian-indefinite factorisation. Only the
    /// triangle selected by <see cref="DenseDirectSolver{T}.Upper"/> is read.
    /// </summary>
    SymmetricIndefinite = 2,
}

/// <summary>
/// Outcome of <see cref="DenseDirectSolver{T}.TryFactorize"/>, the counterpart of nvmath-python 1.1's
/// <c>FactorizeInfo</c>: the factorisation status is returned instead of raised.
/// </summary>
/// <param name="Info">
/// The cuSOLVER <c>info</c> value: 0 on success; <c>i &gt; 0</c> when the factorisation broke down at step i (a zero
/// pivot for LU and Bunch-Kaufman, a leading minor that is not positive for Cholesky); <c>-i</c> when argument i had an
/// illegal value.
/// </param>
/// <param name="Structure">The factorisation that was attempted.</param>
public readonly record struct DenseFactorizeInfo(int Info, DenseMatrixStructure Structure)
{
    /// <summary><c>true</c> when the matrix was factorised and can be solved with.</summary>
    public bool IsSuccess => Info == 0;

    /// <summary>A human-readable description of <see cref="Info"/>, or <c>null</c> on success.</summary>
    public string? Message => Info switch
    {
        0 => null,
        < 0 => $"cuSOLVER factorisation: argument {-Info} had an illegal value.",
        _ => Structure switch
        {
            DenseMatrixStructure.PositiveDefinite => $"The matrix is not positive definite: the leading minor of order {Info} is not positive.",
            DenseMatrixStructure.SymmetricIndefinite => $"The matrix is singular: D({Info},{Info}) is exactly zero.",
            _ => $"The matrix is singular: U({Info},{Info}) is exactly zero.",
        },
    };
}

/// <summary>
/// Stateful dense direct solver for <c>A·X = B</c>, modelled after nvmath-python's <c>nvmath.linalg.DirectSolver</c>.
/// It keeps its own copy of A, the factorisation, the cuSOLVER handle and the workspace, so a matrix is factorised
/// once and then solved for any number of right-hand sides, and the stateless <see cref="DenseSolver"/> setup
/// cost (handle creation, workspace query and allocation) is paid only once.
/// <list type="number">
///   <item><see cref="Factorize"/> (or <see cref="FactorizeAsync"/>) factorises the stored copy of A;
///   <see cref="TryFactorize"/> returns the status instead of throwing.</item>
///   <item><see cref="Solve"/> (or <see cref="SolveAsync"/>) solves for B in place, as often as needed.</item>
///   <item><see cref="SetMatrix"/> replaces the values of A; call <see cref="Factorize"/> again afterwards.</item>
/// </list>
/// Matrices are column-major. An instance should be used by one thread at a time.
/// </summary>
/// <typeparam name="T"><see cref="float"/>, <see cref="double"/> or <see cref="Complex"/> (double-precision complex).</typeparam>
public sealed class DenseDirectSolver<T> : IDisposable, IAsyncDisposable where T : unmanaged, INumberBase<T>
{
    private readonly CudaStream _stream;
    private readonly bool _streamOwned;
    private readonly CuBlasFillMode _uplo;
    private nint _handle;
    private DeviceBuffer<T>? _factors;
    private DeviceBuffer<int>? _ipiv;
    private DeviceBuffer<long>? _ipiv64;          // Bunch-Kaufman pivots widened for Xsytrs
    private DeviceBuffer<int>? _info;
    private DeviceBuffer<T>? _workspace;          // factorisation workspace (_lwork elements)
    private DeviceBuffer<byte>? _solveWorkspace;  // Xsytrs device workspace
    private nint _hostWorkspace;                  // Xsytrs host workspace
    private nuint _hostWorkspaceBytes;
    private int _lwork;
    private bool _disposed;

    /// <summary>Creates a solver for the n×n matrix <paramref name="a"/>, which is copied and not modified.</summary>
    /// <param name="a">Device buffer holding the n×n matrix A in column-major order.</param>
    /// <param name="n">Order of A.</param>
    /// <param name="structure">Factorisation to use. The symmetric factorisations read the lower triangle.</param>
    /// <param name="stream">Optional CUDA stream; a private stream is created if <c>null</c>.</param>
    public DenseDirectSolver(DeviceBuffer<T> a, int n, DenseMatrixStructure structure = DenseMatrixStructure.General, CudaStream? stream = null)
        : this(a, n, structure, upper: false, stream)
    {
    }

    /// <summary>Creates a solver for the n×n matrix <paramref name="a"/>, which is copied and not modified.</summary>
    /// <param name="a">Device buffer holding the n×n matrix A in column-major order.</param>
    /// <param name="n">Order of A.</param>
    /// <param name="structure">Factorisation to use.</param>
    /// <param name="upper">
    /// For <see cref="DenseMatrixStructure.PositiveDefinite"/> and <see cref="DenseMatrixStructure.SymmetricIndefinite"/>:
    /// read the upper triangle of A instead of the lower one (nvmath-python's <c>uplo</c>). Ignored for
    /// <see cref="DenseMatrixStructure.General"/>.
    /// </param>
    /// <param name="stream">Optional CUDA stream; a private stream is created if <c>null</c>.</param>
    public unsafe DenseDirectSolver(DeviceBuffer<T> a, int n, DenseMatrixStructure structure, bool upper, CudaStream? stream = null)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentOutOfRangeException.ThrowIfLessThan(n, 1);
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double) && typeof(T) != typeof(Complex))
        {
            throw new NotSupportedException($"Element type {typeof(T)} is not supported; use float, double or System.Numerics.Complex.");
        }

        if (!Enum.IsDefined(structure))
        {
            throw new ArgumentOutOfRangeException(nameof(structure));
        }

        RequireLength(a, (long)n * n, nameof(a));
        N = n;
        Structure = structure;
        Upper = upper && structure != DenseMatrixStructure.General;
        _uplo = Upper ? CuBlasFillMode.Upper : CuBlasFillMode.Lower;
        _streamOwned = stream is null;
        _stream = stream ?? new CudaStream();

        try
        {
            _handle = CuSolverNative.Create();
            CuSolverNative.SetStream(_handle, _stream.Handle);
            _factors = new DeviceBuffer<T>((long)n * n);
            _info = new DeviceBuffer<int>(1);
            if (structure != DenseMatrixStructure.PositiveDefinite)
            {
                _ipiv = new DeviceBuffer<int>(n);
            }

            if (structure == DenseMatrixStructure.SymmetricIndefinite)
            {
                _ipiv64 = new DeviceBuffer<long>(n);
            }

            _lwork = Math.Max(QueryWorkspace(), 1);
            CopyMatrix(a);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Order of the matrix.</summary>
    public int N { get; }

    /// <summary>The factorisation in use.</summary>
    public DenseMatrixStructure Structure { get; }

    /// <summary>
    /// <c>true</c> when the symmetric factorisations read the upper triangle of A, <c>false</c> for the lower one.
    /// Always <c>false</c> for <see cref="DenseMatrixStructure.General"/>.
    /// </summary>
    public bool Upper { get; }

    /// <summary><c>true</c> once <see cref="Factorize"/> has succeeded for the current matrix values.</summary>
    public bool IsFactorized { get; private set; }

    /// <summary>
    /// When <c>true</c>, the device workspace is freed at the end of every factorisation and solve and allocated
    /// again on the next one, trading allocation time for memory between calls (nvmath-python 1.1's
    /// <c>release_workspace</c>). Default <c>false</c>: the workspace is kept until the solver is disposed.
    /// </summary>
    public bool ReleaseWorkspace { get; set; }

    /// <summary>
    /// Replaces the stored matrix with a copy of <paramref name="a"/> (same order). The factorisation is invalidated;
    /// call <see cref="Factorize"/> before solving again.
    /// </summary>
    /// <param name="a">Device buffer holding the new n×n matrix.</param>
    public void SetMatrix(DeviceBuffer<T> a)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(a);
        RequireLength(a, (long)N * N, nameof(a));
        CopyMatrix(a);
    }

    /// <summary>Factorises the stored matrix and waits for the result.</summary>
    /// <exception cref="InvalidOperationException">
    /// The matrix is singular (LU, Bunch-Kaufman) or not positive definite (Cholesky); <see cref="IsFactorized"/>
    /// stays <c>false</c>. Use <see cref="TryFactorize"/> to get the status without an exception.
    /// </exception>
    public void Factorize() => ThrowIfFailed(TryFactorize());

    /// <summary>Asynchronous version of <see cref="Factorize"/>.</summary>
    /// <param name="ct">Cancellation token.</param>
    public async Task FactorizeAsync(CancellationToken ct = default) =>
        ThrowIfFailed(await TryFactorizeAsync(ct).ConfigureAwait(false));

    /// <summary>
    /// Factorises the stored matrix, waits for the result and returns the status instead of throwing when the matrix
    /// is singular or not positive definite (nvmath-python 1.1's <c>FactorizeInfo</c>). <see cref="IsFactorized"/>
    /// is <c>true</c> exactly when <see cref="DenseFactorizeInfo.IsSuccess"/> is.
    /// </summary>
    public DenseFactorizeInfo TryFactorize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnqueueFactorize();
        _stream.Synchronize();
        return CompleteFactorization();
    }

    /// <summary>Asynchronous version of <see cref="TryFactorize"/>.</summary>
    /// <param name="ct">Cancellation token.</param>
    public async Task<DenseFactorizeInfo> TryFactorizeAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnqueueFactorize();
        await _stream.SynchronizeAsync(ct).ConfigureAwait(false);
        return CompleteFactorization();
    }

    /// <summary>
    /// Solves <c>op(A)·X = B</c> with the current factorisation and waits for the result. <paramref name="b"/> holds
    /// the n×<paramref name="nrhs"/> right-hand sides (column-major) and is overwritten with X.
    /// </summary>
    /// <param name="b">Device buffer of right-hand sides; overwritten with the solution.</param>
    /// <param name="nrhs">Number of right-hand sides.</param>
    /// <param name="transpose">
    /// Solve with Aᵀ instead of A. For <see cref="DenseMatrixStructure.PositiveDefinite"/> this is only allowed for
    /// real types, where Aᵀ = A. For <see cref="DenseMatrixStructure.SymmetricIndefinite"/> Aᵀ = A, so it has no effect.
    /// </param>
    public void Solve(DeviceBuffer<T> b, int nrhs = 1, bool transpose = false)
    {
        EnqueueSolve(b, nrhs, transpose);
        _stream.Synchronize();
        ReleaseWorkspaceIfRequested();
    }

    /// <summary>Asynchronous version of <see cref="Solve"/>.</summary>
    /// <param name="b">Device buffer of right-hand sides; overwritten with the solution.</param>
    /// <param name="nrhs">Number of right-hand sides.</param>
    /// <param name="transpose">Solve with Aᵀ instead of A.</param>
    /// <param name="ct">Cancellation token.</param>
    public async Task SolveAsync(DeviceBuffer<T> b, int nrhs = 1, bool transpose = false, CancellationToken ct = default)
    {
        EnqueueSolve(b, nrhs, transpose);
        await _stream.SynchronizeAsync(ct).ConfigureAwait(false);
        ReleaseWorkspaceIfRequested();
    }

    private unsafe int QueryWorkspace()
    {
        void* a = _factors!.Pointer;
        return Structure switch
        {
            DenseMatrixStructure.General =>
                typeof(T) == typeof(float) ? CuSolverNative.SgetrfBufferSize(_handle, N, N, (float*)a, N)
                : typeof(T) == typeof(double) ? CuSolverNative.DgetrfBufferSize(_handle, N, N, (double*)a, N)
                : CuSolverNative.ZgetrfBufferSize(_handle, N, N, (Complex*)a, N),
            DenseMatrixStructure.PositiveDefinite =>
                typeof(T) == typeof(float) ? CuSolverNative.SpotrfBufferSize(_handle, _uplo, N, (float*)a, N)
                : typeof(T) == typeof(double) ? CuSolverNative.DpotrfBufferSize(_handle, _uplo, N, (double*)a, N)
                : CuSolverNative.ZpotrfBufferSize(_handle, _uplo, N, (Complex*)a, N),
            _ =>
                typeof(T) == typeof(float) ? CuSolverNative.SsytrfBufferSize(_handle, N, (float*)a, N)
                : typeof(T) == typeof(double) ? CuSolverNative.DsytrfBufferSize(_handle, N, (double*)a, N)
                : CuSolverNative.ZsytrfBufferSize(_handle, N, (Complex*)a, N),
        };
    }

    private void CopyMatrix(DeviceBuffer<T> a)
    {
        IsFactorized = false;
        if (a.Length == _factors!.Length)
        {
            _factors.CopyFrom(a, _stream);
        }
        else
        {
            unsafe
            {
                CudaRuntime.MemcpyAsync(_factors.Pointer, a.Pointer, _factors.SizeInBytes, CudaMemcpyKind.DeviceToDevice, _stream.Handle);
            }
        }
    }

    private unsafe void EnqueueFactorize()
    {
        IsFactorized = false;
        _workspace ??= new DeviceBuffer<T>(_lwork);
        void* a = _factors!.Pointer;
        void* w = _workspace.Pointer;
        int* info = (int*)_info!.Pointer;
        switch (Structure)
        {
            case DenseMatrixStructure.General:
            {
                int* ipiv = (int*)_ipiv!.Pointer;
                if (typeof(T) == typeof(float))
                {
                    CuSolverNative.Sgetrf(_handle, N, N, (float*)a, N, (float*)w, ipiv, info);
                }
                else if (typeof(T) == typeof(double))
                {
                    CuSolverNative.Dgetrf(_handle, N, N, (double*)a, N, (double*)w, ipiv, info);
                }
                else
                {
                    CuSolverNative.Zgetrf(_handle, N, N, (Complex*)a, N, (Complex*)w, ipiv, info);
                }

                break;
            }

            case DenseMatrixStructure.PositiveDefinite:
                if (typeof(T) == typeof(float))
                {
                    CuSolverNative.Spotrf(_handle, _uplo, N, (float*)a, N, (float*)w, _lwork, info);
                }
                else if (typeof(T) == typeof(double))
                {
                    CuSolverNative.Dpotrf(_handle, _uplo, N, (double*)a, N, (double*)w, _lwork, info);
                }
                else
                {
                    CuSolverNative.Zpotrf(_handle, _uplo, N, (Complex*)a, N, (Complex*)w, _lwork, info);
                }

                break;

            default:
            {
                int* ipiv = (int*)_ipiv!.Pointer;
                if (typeof(T) == typeof(float))
                {
                    CuSolverNative.Ssytrf(_handle, _uplo, N, (float*)a, N, ipiv, (float*)w, _lwork, info);
                }
                else if (typeof(T) == typeof(double))
                {
                    CuSolverNative.Dsytrf(_handle, _uplo, N, (double*)a, N, ipiv, (double*)w, _lwork, info);
                }
                else
                {
                    CuSolverNative.Zsytrf(_handle, _uplo, N, (Complex*)a, N, ipiv, (Complex*)w, _lwork, info);
                }

                break;
            }
        }
    }

    // Runs after the factorisation finished on the stream.
    private DenseFactorizeInfo CompleteFactorization()
    {
        var result = new DenseFactorizeInfo(_info!.ToArray()[0], Structure);
        if (result.IsSuccess && Structure == DenseMatrixStructure.SymmetricIndefinite)
        {
            // sytrf produces 32-bit pivots, the only sytrs (Xsytrs) takes 64-bit ones. The values keep their sign
            // (negative entries mark 2×2 pivot blocks), so a plain widening is exact.
            int[] pivots = _ipiv!.ToArray();
            long[] wide = new long[pivots.Length];
            for (int i = 0; i < pivots.Length; i++)
            {
                wide[i] = pivots[i];
            }

            _ipiv64!.CopyFrom(wide);
        }

        IsFactorized = result.IsSuccess;
        ReleaseWorkspaceIfRequested();
        if (result.IsSuccess)
        {
            NVMathLog.Debug("DenseDirectSolver", () => $"Factorised {N}x{N} {typeof(T).Name} matrix ({Structure}).");
        }

        return result;
    }

    private static void ThrowIfFailed(DenseFactorizeInfo info)
    {
        if (!info.IsSuccess)
        {
            throw new InvalidOperationException(info.Message);
        }
    }

    private unsafe void EnqueueSolve(DeviceBuffer<T> b, int nrhs, bool transpose)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentOutOfRangeException.ThrowIfLessThan(nrhs, 1);
        RequireLength(b, (long)N * nrhs, nameof(b));
        if (!IsFactorized)
        {
            throw new InvalidOperationException("Call Factorize() before Solve.");
        }

        void* a = _factors!.Pointer;
        void* x = b.Pointer;
        int* info = (int*)_info!.Pointer;
        switch (Structure)
        {
            case DenseMatrixStructure.General:
            {
                int trans = transpose ? (int)CuBlasOperation.Transpose : (int)CuBlasOperation.None;
                int* ipiv = (int*)_ipiv!.Pointer;
                if (typeof(T) == typeof(float))
                {
                    CuSolverNative.Sgetrs(_handle, trans, N, nrhs, (float*)a, N, ipiv, (float*)x, N, info);
                }
                else if (typeof(T) == typeof(double))
                {
                    CuSolverNative.Dgetrs(_handle, trans, N, nrhs, (double*)a, N, ipiv, (double*)x, N, info);
                }
                else
                {
                    CuSolverNative.Zgetrs(_handle, trans, N, nrhs, (Complex*)a, N, ipiv, (Complex*)x, N, info);
                }

                return;
            }

            case DenseMatrixStructure.PositiveDefinite:
                if (transpose && typeof(T) == typeof(Complex))
                {
                    throw new NotSupportedException("A transposed solve of a Hermitian matrix is not supported; conjugate B and X instead.");
                }

                if (typeof(T) == typeof(float))
                {
                    CuSolverNative.Spotrs(_handle, _uplo, N, nrhs, (float*)a, N, (float*)x, N, info);
                }
                else if (typeof(T) == typeof(double))
                {
                    CuSolverNative.Dpotrs(_handle, _uplo, N, nrhs, (double*)a, N, (double*)x, N, info);
                }
                else
                {
                    CuSolverNative.Zpotrs(_handle, _uplo, N, nrhs, (Complex*)a, N, (Complex*)x, N, info);
                }

                return;

            default:
            {
                // Aᵀ = A for a (complex) symmetric matrix, so transpose needs no special handling.
                CudaDataType type = typeof(T) == typeof(float) ? CudaDataType.R_32F
                    : typeof(T) == typeof(double) ? CudaDataType.R_64F
                    : CudaDataType.C_64F;
                long* ipiv = (long*)_ipiv64!.Pointer;
                (nuint deviceBytes, nuint hostBytes) = CuSolverNative.XsytrsBufferSize(
                    _handle, _uplo, N, nrhs, type, a, N, ipiv, type, x, N);
                if (_solveWorkspace is null || _solveWorkspace.SizeInBytes < deviceBytes)
                {
                    _solveWorkspace?.Dispose();
                    _solveWorkspace = null;
                    _solveWorkspace = new DeviceBuffer<byte>((long)Math.Max(deviceBytes, 1));
                }

                if (_hostWorkspaceBytes < hostBytes)
                {
                    FreeHostWorkspace();
                    _hostWorkspace = (nint)NativeMemory.Alloc(hostBytes);
                    _hostWorkspaceBytes = hostBytes;
                }

                CuSolverNative.Xsytrs(_handle, _uplo, N, nrhs, type, a, N, ipiv, type, x, N,
                    _solveWorkspace.Pointer, deviceBytes, (void*)_hostWorkspace, hostBytes, info);
                return;
            }
        }
    }

    private void ReleaseWorkspaceIfRequested()
    {
        if (!ReleaseWorkspace)
        {
            return;
        }

        _workspace?.Dispose();
        _workspace = null;
        _solveWorkspace?.Dispose();
        _solveWorkspace = null;
    }

    private unsafe void FreeHostWorkspace()
    {
        if (_hostWorkspace != 0)
        {
            NativeMemory.Free((void*)_hostWorkspace);
            _hostWorkspace = 0;
            _hostWorkspaceBytes = 0;
        }
    }

    private static void RequireLength<TElem>(DeviceBuffer<TElem> buffer, long required, string name)
        where TElem : unmanaged, INumberBase<TElem>
    {
        if (buffer.Length < required)
        {
            throw new ArgumentException($"The buffer holds {buffer.Length} elements but {required} are required.", name);
        }
    }

    /// <inheritdoc/>
    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        try
        {
            _stream.Synchronize(); // queued work may still use the factors and workspace
        }
        catch (Exception)
        {
            // The context may already be broken; keep releasing resources.
        }

        if (_handle != 0)
        {
            try
            {
                CuSolverNative.Destroy(_handle);
            }
            catch (Exception)
            {
                // Reported through the native Check helper.
            }

            _handle = 0;
        }

        _workspace?.Dispose();
        _solveWorkspace?.Dispose();
        FreeHostWorkspace();
        _ipiv?.Dispose();
        _ipiv64?.Dispose();
        _info?.Dispose();
        _factors?.Dispose();
        if (_streamOwned)
        {
            _stream.Dispose();
        }
    }
}
