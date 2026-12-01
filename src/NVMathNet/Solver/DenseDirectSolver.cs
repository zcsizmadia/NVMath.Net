// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;
using NVMathNet.Interop;

namespace NVMathNet.Solver;

/// <summary>Which factorisation <see cref="DenseDirectSolver{T}"/> uses.</summary>
public enum DenseMatrixStructure
{
    /// <summary>General square matrix: LU factorisation with partial pivoting (<c>getrf</c> / <c>getrs</c>).</summary>
    General = 0,

    /// <summary>
    /// Symmetric (real) or Hermitian (complex) positive-definite matrix: Cholesky factorisation
    /// (<c>potrf</c> / <c>potrs</c>). Only the lower triangle of A is read.
    /// </summary>
    PositiveDefinite = 1,
}

/// <summary>
/// Stateful dense direct solver for <c>A·X = B</c>, modelled after nvmath-python's <c>nvmath.linalg.DirectSolver</c>.
/// It keeps its own copy of A, the factorisation, the cuSOLVER handle and the workspace, so a matrix is factorised
/// once and then solved for any number of right-hand sides, and the stateless <see cref="DenseSolver"/> setup
/// cost (handle creation, workspace query and allocation) is paid only once.
/// <list type="number">
///   <item><see cref="Factorize"/> (or <see cref="FactorizeAsync"/>) factorises the stored copy of A.</item>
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
    private nint _handle;
    private DeviceBuffer<T>? _factors;
    private DeviceBuffer<int>? _ipiv;
    private DeviceBuffer<int>? _info;
    private DeviceBuffer<T>? _workspace;
    private int _lwork;
    private bool _disposed;

    /// <summary>Creates a solver for the n×n matrix <paramref name="a"/>, which is copied and not modified.</summary>
    /// <param name="a">Device buffer holding the n×n matrix A in column-major order.</param>
    /// <param name="n">Order of A.</param>
    /// <param name="structure">Factorisation to use.</param>
    /// <param name="stream">Optional CUDA stream; a private stream is created if <c>null</c>.</param>
    public unsafe DenseDirectSolver(DeviceBuffer<T> a, int n, DenseMatrixStructure structure = DenseMatrixStructure.General, CudaStream? stream = null)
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
        _streamOwned = stream is null;
        _stream = stream ?? new CudaStream();

        try
        {
            _handle = CuSolverNative.Create();
            CuSolverNative.SetStream(_handle, _stream.Handle);
            _factors = new DeviceBuffer<T>((long)n * n);
            _info = new DeviceBuffer<int>(1);
            if (structure == DenseMatrixStructure.General)
            {
                _ipiv = new DeviceBuffer<int>(n);
            }

            _lwork = Math.Max(QueryWorkspace(), 1);
            _workspace = new DeviceBuffer<T>(_lwork);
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

    /// <summary><c>true</c> once <see cref="Factorize"/> has succeeded for the current matrix values.</summary>
    public bool IsFactorized { get; private set; }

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
    /// The matrix is singular (LU) or not positive definite (Cholesky); <see cref="IsFactorized"/> stays <c>false</c>.
    /// </exception>
    public void Factorize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnqueueFactorize();
        _stream.Synchronize();
        CheckFactorization();
    }

    /// <summary>Asynchronous version of <see cref="Factorize"/>.</summary>
    /// <param name="ct">Cancellation token.</param>
    public async Task FactorizeAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnqueueFactorize();
        await _stream.SynchronizeAsync(ct).ConfigureAwait(false);
        CheckFactorization();
    }

    /// <summary>
    /// Solves <c>op(A)·X = B</c> with the current factorisation and waits for the result. <paramref name="b"/> holds
    /// the n×<paramref name="nrhs"/> right-hand sides (column-major) and is overwritten with X.
    /// </summary>
    /// <param name="b">Device buffer of right-hand sides; overwritten with the solution.</param>
    /// <param name="nrhs">Number of right-hand sides.</param>
    /// <param name="transpose">
    /// Solve with Aᵀ instead of A. For <see cref="DenseMatrixStructure.PositiveDefinite"/> this is only allowed for
    /// real types, where Aᵀ = A.
    /// </param>
    public void Solve(DeviceBuffer<T> b, int nrhs = 1, bool transpose = false)
    {
        EnqueueSolve(b, nrhs, transpose);
        _stream.Synchronize();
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
    }

    private unsafe int QueryWorkspace()
    {
        void* a = _factors!.Pointer;
        if (Structure == DenseMatrixStructure.General)
        {
            return typeof(T) == typeof(float) ? CuSolverNative.SgetrfBufferSize(_handle, N, N, (float*)a, N)
                : typeof(T) == typeof(double) ? CuSolverNative.DgetrfBufferSize(_handle, N, N, (double*)a, N)
                : CuSolverNative.ZgetrfBufferSize(_handle, N, N, (Complex*)a, N);
        }

        return typeof(T) == typeof(float) ? CuSolverNative.SpotrfBufferSize(_handle, CuBlasFillMode.Lower, N, (float*)a, N)
            : typeof(T) == typeof(double) ? CuSolverNative.DpotrfBufferSize(_handle, CuBlasFillMode.Lower, N, (double*)a, N)
            : CuSolverNative.ZpotrfBufferSize(_handle, CuBlasFillMode.Lower, N, (Complex*)a, N);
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
        void* a = _factors!.Pointer;
        void* w = _workspace!.Pointer;
        int* info = (int*)_info!.Pointer;
        if (Structure == DenseMatrixStructure.General)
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
        }
        else if (typeof(T) == typeof(float))
        {
            CuSolverNative.Spotrf(_handle, CuBlasFillMode.Lower, N, (float*)a, N, (float*)w, _lwork, info);
        }
        else if (typeof(T) == typeof(double))
        {
            CuSolverNative.Dpotrf(_handle, CuBlasFillMode.Lower, N, (double*)a, N, (double*)w, _lwork, info);
        }
        else
        {
            CuSolverNative.Zpotrf(_handle, CuBlasFillMode.Lower, N, (Complex*)a, N, (Complex*)w, _lwork, info);
        }
    }

    private void CheckFactorization()
    {
        int info = _info!.ToArray()[0];
        if (info < 0)
        {
            throw new InvalidOperationException($"cuSOLVER factorisation: argument {-info} had an illegal value.");
        }

        if (info > 0)
        {
            throw new InvalidOperationException(Structure == DenseMatrixStructure.General
                ? $"The matrix is singular: U({info},{info}) is exactly zero."
                : $"The matrix is not positive definite: the leading minor of order {info} is not positive.");
        }

        IsFactorized = true;
        NVMathLog.Debug("DenseDirectSolver", () => $"Factorised {N}x{N} {typeof(T).Name} matrix ({Structure}).");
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
        if (Structure == DenseMatrixStructure.General)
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

        if (transpose && typeof(T) == typeof(Complex))
        {
            throw new NotSupportedException("A transposed solve of a Hermitian matrix is not supported; conjugate B and X instead.");
        }

        if (typeof(T) == typeof(float))
        {
            CuSolverNative.Spotrs(_handle, CuBlasFillMode.Lower, N, nrhs, (float*)a, N, (float*)x, N, info);
        }
        else if (typeof(T) == typeof(double))
        {
            CuSolverNative.Dpotrs(_handle, CuBlasFillMode.Lower, N, nrhs, (double*)a, N, (double*)x, N, info);
        }
        else
        {
            CuSolverNative.Zpotrs(_handle, CuBlasFillMode.Lower, N, nrhs, (Complex*)a, N, (Complex*)x, N, info);
        }
    }

    private static void RequireLength(DeviceBuffer<T> buffer, long required, string name)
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
        _ipiv?.Dispose();
        _info?.Dispose();
        _factors?.Dispose();
        if (_streamOwned)
        {
            _stream.Dispose();
        }
    }
}
