// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;

using NVMathNet.Interop;
using NVMathNet.Memory;

namespace NVMathNet.Tensor;

/// <summary>
/// Stateful cuTENSOR contraction wrapper.
/// Mirrors the design of <c>nvmath.tensor.TensorContraction</c>:
/// <list type="number">
///   <item><description>Construct with tensor descriptors.</description></item>
///   <item><description>Call <see cref="PlanAsync"/> to build the plan and select an algorithm.</description></item>
///   <item><description>Call <see cref="ExecuteAsync(nint, nint, nint, nint, double, double, CancellationToken)"/> to perform the contraction.</description></item>
///   <item><description>Dispose to release CUDA resources.</description></item>
/// </list>
/// Computes: D[modeD] = alpha * A[modeA] * B[modeB] + beta * C[modeC]
/// </summary>
public sealed class TensorContraction : IAsyncDisposable, IDisposable
{
    // ── cuTENSOR handles ───────────────────────────────────────────────────────

    private readonly nint _handle;
    private readonly nint _descA;
    private readonly nint _descB;
    private readonly nint _descC;
    private readonly nint _descD;
    private readonly nint _opDesc;
    private readonly nint _planPref;
    private nint _plan;
    private bool _planned;
    private bool _disposed;

    // ── Workspace ─────────────────────────────────────────────────────────────

    private nint   _workspacePtr;
    private Workspace _workspace;
    private ulong  _workspaceSize;

    private readonly TensorContractionOptions _options;
    private readonly CudaStream _ownedStream;
    private readonly bool _streamOwned;

    // ── Tensor descriptors (passed in by caller) ──────────────────────────────

    private readonly long[] _extentA, _extentB, _extentC, _extentD;
    private readonly int[]  _modeA,   _modeB,   _modeC,   _modeD;
    private readonly CudaDataType    _typeA,   _typeB,   _typeC,   _typeD;
    private readonly nint            _computeDesc;

    /// <summary>
    /// Creates a TensorContraction descriptor.
    /// </summary>
    /// <param name="extentA">Sizes of each dimension of A.</param>
    /// <param name="modeA">Mode labels for A (one per dimension).</param>
    /// <param name="extentB">Sizes of each dimension of B.</param>
    /// <param name="modeB">Mode labels for B.</param>
    /// <param name="extentC">Sizes of each dimension of C.</param>
    /// <param name="modeC">Mode labels for C.</param>
    /// <param name="extentD">Sizes of each dimension of D (output); often same as extentC.</param>
    /// <param name="modeD">Mode labels for D.</param>
    /// <param name="dataType">Element type for all tensors (default: float32).</param>
    /// <param name="options">Operation options; <c>null</c> uses defaults.</param>
    /// <param name="stream">Optional external stream.</param>
    public TensorContraction(
        long[] extentA, int[] modeA,
        long[] extentB, int[] modeB,
        long[] extentC, int[] modeC,
        long[] extentD, int[] modeD,
        TensorDataType dataType = TensorDataType.Float32,
        TensorContractionOptions? options = null,
        CudaStream? stream = null)
    {
        ArgumentNullException.ThrowIfNull(extentA); ArgumentNullException.ThrowIfNull(modeA);
        ArgumentNullException.ThrowIfNull(extentB); ArgumentNullException.ThrowIfNull(modeB);
        ArgumentNullException.ThrowIfNull(extentC); ArgumentNullException.ThrowIfNull(modeC);
        ArgumentNullException.ThrowIfNull(extentD); ArgumentNullException.ThrowIfNull(modeD);

        _extentA = (long[])extentA.Clone(); _modeA = (int[])modeA.Clone();
        _extentB = (long[])extentB.Clone(); _modeB = (int[])modeB.Clone();
        _extentC = (long[])extentC.Clone(); _modeC = (int[])modeC.Clone();
        _extentD = (long[])extentD.Clone(); _modeD = (int[])modeD.Clone();

        _typeA = _typeB = _typeC = _typeD = (CudaDataType)(int)dataType;
        _computeDesc = ResolveComputeDesc(dataType);
        _options = options ?? new TensorContractionOptions();
        _ownedStream = stream ?? new CudaStream();
        _streamOwned = stream is null;

        _handle = CuTensorNative.Create();

        long[]? stridesA = ValidateStrides(_options.StridesA, _extentA, "StridesA");
        long[]? stridesB = ValidateStrides(_options.StridesB, _extentB, "StridesB");
        long[]? stridesC = ValidateStrides(_options.StridesC, _extentC, "StridesC");
        long[]? stridesD = stridesC is null ? null : ValidateStrides(stridesC, _extentD, "StridesC (applied to D)");
        _requiredA = RequiredElements(_extentA, stridesA);
        _requiredB = RequiredElements(_extentB, stridesB);
        _requiredC = RequiredElements(_extentC, stridesC);
        _requiredD = RequiredElements(_extentD, stridesD);

        _descA = CuTensorNative.CreateTensorDescriptor(_handle, (uint)_extentA.Length, _extentA, stridesA, _typeA);
        _descB = CuTensorNative.CreateTensorDescriptor(_handle, (uint)_extentB.Length, _extentB, stridesB, _typeB);
        _descC = CuTensorNative.CreateTensorDescriptor(_handle, (uint)_extentC.Length, _extentC, stridesC, _typeC);
        _descD = CuTensorNative.CreateTensorDescriptor(_handle, (uint)_extentD.Length, _extentD, stridesD, _typeD);

        _opDesc = CuTensorNative.CreateContraction(
            _handle,
            _descA, _modeA, CuTensorOperator.Identity,
            _descB, _modeB, CuTensorOperator.Identity,
            _descC, _modeC, CuTensorOperator.Identity,
            _descD, _modeD,
            _computeDesc);

        _planPref = CuTensorNative.CreatePlanPreference(_handle, ResolveAlgo());
    }

    private readonly long _requiredA, _requiredB, _requiredC, _requiredD;

    private static long[]? ValidateStrides(long[]? strides, long[] extent, string name)
    {
        if (strides is null)
        {
            return null;
        }

        if (strides.Length != extent.Length)
        {
            throw new ArgumentException($"{name} has {strides.Length} entries but the tensor has {extent.Length} modes.", nameof(TensorContractionOptions));
        }

        if (strides.Any(s => s < 1))
        {
            throw new ArgumentException($"{name} entries must be at least 1.", nameof(TensorContractionOptions));
        }

        return (long[])strides.Clone();
    }

    // Elements spanned by a tensor: 1 + sum((extent - 1) * stride), or the product of the extents when packed.
    private static long RequiredElements(long[] extent, long[]? strides)
    {
        if (strides is null)
        {
            return extent.Aggregate(1L, (a, e) => a * e);
        }

        long span = 1;
        for (int i = 0; i < extent.Length; i++)
        {
            span += (extent[i] - 1) * strides[i];
        }

        return span;
    }

    private CuTensorAlgo ResolveAlgo() =>
        _options.AutotuneMode switch
        {
            ContractionAutotuneMode.Auto      => CuTensorAlgo.DefaultPatient,
            ContractionAutotuneMode.Benchmark => CuTensorAlgo.DefaultPatient,
            _                                 => (CuTensorAlgo)_options.Algorithm,
        };

    internal static nint ResolveComputeDesc(TensorDataType dt) =>
        dt switch
        {
            TensorDataType.Float16    => CuTensorNative.ComputeDesc32F, // cuTENSOR pairs 16F data with 32F compute and float scalars
            TensorDataType.Float32    => CuTensorNative.ComputeDesc32F,
            TensorDataType.Float64    => CuTensorNative.ComputeDesc64F,
            TensorDataType.Complex64  => CuTensorNative.ComputeDesc32F,
            TensorDataType.Complex128 => CuTensorNative.ComputeDesc64F,
            _ => CuTensorNative.ComputeDesc32F
        };

    // ── Plan ──────────────────────────────────────────────────────────────────

    /// <summary>Selects the best contraction algorithm on a background thread.</summary>
    public async Task PlanAsync(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_planned)
        {
            return;
        }

        await Task.Run(DoPlan, ct).ConfigureAwait(false);
    }

    /// <summary>Synchronously selects the best contraction algorithm.</summary>
    public void Plan()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_planned)
        {
            return;
        }

        DoPlan();
    }

    private unsafe void DoPlan()
    {
        _workspaceSize = CuTensorNative.EstimateWorkspaceSize(
            _handle, _opDesc, _planPref,
            (CuTensorWorksizePreference)_options.WorksizePreference);

        if (_workspaceSize > 0)
        {
            _workspace = new Workspace((nuint)_workspaceSize);
            _workspacePtr = _workspace.PointerAsInt;
        }

        _plan = CuTensorNative.CreatePlan(_handle, _opDesc, _planPref, _workspaceSize);
        _planned = true;
    }

    // ── Execute ───────────────────────────────────────────────────────────────

    /// <summary>
    /// Asynchronously performs D = alpha*A*B + beta*C.
    /// Completes when the GPU kernel finishes if <see cref="TensorContractionOptions.Blocking"/> is <c>true</c>.
    /// </summary>
    public Task ExecuteAsync(
        nint pA, nint pB, nint pC, nint pD,
        double alpha = 1.0, double beta = 0.0,
        CancellationToken ct = default) =>
        ExecuteAsync(pA, pB, pC, pD, new Complex(alpha, 0), new Complex(beta, 0), ct);

    /// <summary>
    /// Asynchronously performs D = alpha*A*B + beta*C with complex scalars. A non-zero imaginary part requires a
    /// complex data type (<see cref="TensorDataType.Complex64"/> or <see cref="TensorDataType.Complex128"/>).
    /// </summary>
    public async Task ExecuteAsync(
        nint pA, nint pB, nint pC, nint pD,
        Complex alpha, Complex beta,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_planned)
        {
            throw new InvalidOperationException("Call Plan() or PlanAsync() before Execute.");
        }

        RunContraction(pA, pB, pC, pD, alpha, beta);
        if (_options.Blocking)
        {
            await _ownedStream.SynchronizeAsync(ct).ConfigureAwait(false);
        }
    }

    /// <summary>Synchronously performs the tensor contraction.</summary>
    public void Execute(
        nint pA, nint pB, nint pC, nint pD,
        double alpha = 1.0, double beta = 0.0) =>
        Execute(pA, pB, pC, pD, new Complex(alpha, 0), new Complex(beta, 0));

    /// <summary>Synchronously performs the tensor contraction with complex scalars.</summary>
    public void Execute(
        nint pA, nint pB, nint pC, nint pD,
        Complex alpha, Complex beta)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_planned)
        {
            throw new InvalidOperationException("Call Plan() or PlanAsync() before Execute.");
        }

        RunContraction(pA, pB, pC, pD, alpha, beta);
        if (_options.Blocking)
        {
            _ownedStream.Synchronize();
        }
    }

    /// <inheritdoc cref="ExecuteAsync(nint, nint, nint, nint, double, double, CancellationToken)"/>
    public Task ExecuteAsync<T>(
        DeviceBuffer<T> a, DeviceBuffer<T> b, DeviceBuffer<T> c, DeviceBuffer<T> d,
        double alpha = 1.0, double beta = 0.0,
        CancellationToken ct = default) where T : unmanaged, INumberBase<T> =>
        ExecuteAsync(a, b, c, d, new Complex(alpha, 0), new Complex(beta, 0), ct);

    /// <inheritdoc cref="ExecuteAsync(nint, nint, nint, nint, Complex, Complex, CancellationToken)"/>
    public Task ExecuteAsync<T>(
        DeviceBuffer<T> a, DeviceBuffer<T> b, DeviceBuffer<T> c, DeviceBuffer<T> d,
        Complex alpha, Complex beta,
        CancellationToken ct = default) where T : unmanaged, INumberBase<T>
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        ArgumentNullException.ThrowIfNull(d);
        RequireLength(a, _requiredA, nameof(a));
        RequireLength(b, _requiredB, nameof(b));
        RequireLength(c, _requiredC, nameof(c));
        RequireLength(d, _requiredD, nameof(d));
        return ExecuteAsync(a.PointerAsInt, b.PointerAsInt, c.PointerAsInt, d.PointerAsInt, alpha, beta, ct);
    }

    // cuTENSOR does no bounds checking; an undersized buffer corrupts memory. Compare bytes, because complex64 data
    // is often held in a DeviceBuffer<float> (two floats per value).
    private void RequireLength<T>(DeviceBuffer<T> buffer, long requiredElements, string name) where T : unmanaged, INumberBase<T>
    {
        long requiredBytes = requiredElements * ElementSize(_typeA);
        if ((long)buffer.SizeInBytes < requiredBytes)
        {
            throw new ArgumentException($"The buffer holds {buffer.SizeInBytes} bytes but the tensor layout spans {requiredElements} elements ({requiredBytes} bytes).", name);
        }
    }

    private static int ElementSize(CudaDataType type) => (TensorDataType)(int)type switch
    {
        TensorDataType.Float16 or TensorDataType.BFloat16 => 2,
        TensorDataType.Float32 => 4,
        TensorDataType.Float64 or TensorDataType.Complex64 => 8,
        TensorDataType.Complex128 => 16,
        _ => 1,
    };

    private unsafe void RunContraction(nint pA, nint pB, nint pC, nint pD, Complex alpha, Complex beta)
    {
        // cuTENSOR reads the scalars with the compute type (half, float or double; complex for complex data).
        Span<byte> aStore = stackalloc byte[AlignedScalar.StorageSize];
        Span<byte> bStore = stackalloc byte[AlignedScalar.StorageSize];
        bool complexData = TensorScalars.IsComplex(_typeA);
        byte* a = TensorScalars.Store(aStore, alpha, _computeDesc, complexData);
        byte* b = TensorScalars.Store(bStore, beta, _computeDesc, complexData);
        CuTensorNative.Contract(
            _handle, _plan,
            a, (void*)pA, (void*)pB,
            b, (void*)pC, (void*)pD,
            (void*)_workspacePtr, _workspaceSize,
            _ownedStream.Handle);
    }

    /// <summary>Waits for all work on the internal stream to complete.</summary>
    public Task SynchronizeAsync(CancellationToken ct = default) =>
        _ownedStream.SynchronizeAsync(ct);

    // ── Dispose ───────────────────────────────────────────────────────────────
    /// <inheritdoc/>
    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        await _ownedStream.SynchronizeAsync().ConfigureAwait(false);
        DisposeCore();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        DisposeCore();
    }

    private unsafe void DisposeCore()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        try
        {
            _ownedStream.Synchronize(); // queued work may still use the plan and workspace
        }
        catch (Exception)
        {
            // The context may already be broken; keep releasing resources.
        }

        if (_plan    != default)
        {
            CuTensorNative.DestroyPlan(_plan);
        }

        if (_planPref != default)
        {
            CuTensorNative.DestroyPlanPreference(_planPref);
        }

        if (_opDesc  != default)
        {
            CuTensorNative.DestroyOperationDescriptor(_opDesc);
        }

        if (_descD   != default)
        {
            CuTensorNative.DestroyTensorDescriptor(_descD);
        }

        if (_descC   != default)
        {
            CuTensorNative.DestroyTensorDescriptor(_descC);
        }

        if (_descB   != default)
        {
            CuTensorNative.DestroyTensorDescriptor(_descB);
        }

        if (_descA   != default)
        {
            CuTensorNative.DestroyTensorDescriptor(_descA);
        }

        if (_handle  != default)
        {
            CuTensorNative.Destroy(_handle);
        }

        if (_workspacePtr != 0)
        {
            _workspace.Dispose();
            _workspacePtr = 0;
        }

        if (_streamOwned)
        {
            _ownedStream.Dispose();
        }
    }
}
