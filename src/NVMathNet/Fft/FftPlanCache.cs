// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using NVMathNet.Interop;

namespace NVMathNet.Fft;

/// <summary>
/// Process-wide cache of cuFFT plans used by the one-shot helpers (<see cref="Fft.FftAsync"/>,
/// <see cref="Fft.IFftAsync"/>, <see cref="Fft.RFftAsync(DeviceBuffer{double}, long[], int[], CudaStream, FftOptions, CancellationToken)"/>,
/// <see cref="Fft.IRFftAsync(DeviceBuffer{System.Numerics.Complex}, long[], int[], CudaStream, FftOptions, CancellationToken)"/>
/// and their overloads). A repeated call with the same device, shape, axes, transform type, precision, in-place flag
/// and normalization reuses an idle plan instead of creating a new one, which is the expensive part of a small FFT.
/// Concurrent calls with the same problem each get their own plan. Idle plans keep their cuFFT work area allocated;
/// when more than <see cref="MaxEntries"/> are idle the least recently used one is disposed, and <see cref="Clear"/>
/// frees them all. Caching is enabled by default. Plans created with the <see cref="Fft"/> constructor are never cached.
/// </summary>
public static class FftPlanCache
{
    private sealed record Entry(string Key, Fft Plan);

    private static readonly object _lock = new();
    private static readonly LinkedList<Entry> _lru = new(); // most recently returned first
    private static readonly Dictionary<string, List<LinkedListNode<Entry>>> _byKey = new();
    private static long _hits;
    private static long _misses;

    /// <summary>
    /// Whether the one-shot helpers cache plans. Default: <c>true</c>. Disabling it does not free idle plans; call
    /// <see cref="Clear"/> for that.
    /// </summary>
    public static bool Enabled { get; set; } = true;

    /// <summary>
    /// Maximum number of idle plans kept (default 16). Beyond it the least recently used plan is disposed.
    /// </summary>
    public static int MaxEntries { get; set; } = 16;

    /// <summary>Number of idle plans currently cached.</summary>
    public static int Count
    {
        get
        {
            lock (_lock)
            {
                return _lru.Count;
            }
        }
    }

    /// <summary>Number of one-shot transforms that reused a cached plan since the process started or <see cref="Clear"/>.</summary>
    public static long Hits => Interlocked.Read(ref _hits);

    /// <summary>Number of one-shot transforms that had to create a plan while caching was enabled.</summary>
    public static long Misses => Interlocked.Read(ref _misses);

    /// <summary>Disposes all idle plans (freeing their GPU memory) and resets the hit and miss counters.</summary>
    public static void Clear()
    {
        List<Fft> evicted;
        lock (_lock)
        {
            evicted = [.. _lru.Select(e => e.Plan)];
            _lru.Clear();
            _byKey.Clear();
        }

        Interlocked.Exchange(ref _hits, 0);
        Interlocked.Exchange(ref _misses, 0);
        evicted.ForEach(p => p.Dispose());
    }

    internal static string BuildKey(long[] shape, int[] axes, FftOptions options, bool doublePrecision) =>
        string.Join('|',
            CudaRuntime.GetDevice(),
            string.Join(',', shape),
            string.Join(',', axes),
            options.FftType ?? FftType.C2C,
            doublePrecision,
            options.InPlace,
            options.Normalization);

    internal static Fft? TryRent(string key)
    {
        lock (_lock)
        {
            if (_byKey.TryGetValue(key, out var nodes) && nodes.Count > 0)
            {
                var node = nodes[^1];
                Remove(node);
                Interlocked.Increment(ref _hits);
                return node.Value.Plan;
            }
        }

        Interlocked.Increment(ref _misses);
        return null;
    }

    /// <summary>Caches an idle plan; returns <c>false</c> (and the caller disposes it) if caching is disabled.</summary>
    internal static bool TryReturn(string key, Fft plan)
    {
        if (!Enabled || MaxEntries < 1)
        {
            return false;
        }

        List<Fft> evicted = [];
        lock (_lock)
        {
            var node = _lru.AddFirst(new Entry(key, plan));
            if (!_byKey.TryGetValue(key, out var nodes))
            {
                _byKey[key] = nodes = [];
            }

            nodes.Add(node);
            while (_lru.Count > MaxEntries)
            {
                var oldest = _lru.Last!;
                Remove(oldest);
                evicted.Add(oldest.Value.Plan);
            }
        }

        evicted.ForEach(p => p.Dispose());
        return true;
    }

    private static void Remove(LinkedListNode<Entry> node)
    {
        _lru.Remove(node);
        var nodes = _byKey[node.Value.Key];
        nodes.Remove(node);
        if (nodes.Count == 0)
        {
            _byKey.Remove(node.Value.Key);
        }
    }
}
