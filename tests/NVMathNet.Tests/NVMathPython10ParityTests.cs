// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;
using NVMathNet.Fft;
using NVMathNet.Interop;
using NVMathNet.LinAlg;
using NVMathNet.Solver;
using NVMathNet.Tensor;
using FftPlan = NVMathNet.Fft.Fft;

namespace NVMathNet.Tests;

/// <summary>
/// Features and regressions mirrored from nvmath-python 0.9 / 1.0. Requires a CUDA-capable GPU.
/// </summary>
public sealed class NVMathPython10ParityTests
{
    // nvmath-python 0.9.0 fixed C2R FFTs silently corrupting their input: cuFFT may overwrite the input of an
    // out-of-place multi-dimensional complex-to-real transform, so repeating the transform gave wrong results.
    [Test]
    public async Task IRFft_2D_DoesNotModifyInput_AndIsRepeatable()
    {
        const int Rows = 8, Cols = 16;
        var rnd = new Random(7);
        double[] x = [.. Enumerable.Range(0, Rows * Cols).Select(_ => rnd.NextDouble() - 0.5)];
        using var real = new DeviceBuffer<double>(x.Length);
        real.CopyFrom(x);
        using var spec = await FftPlan.RFftAsync(real, [Rows, Cols]);
        Complex[] specBefore = spec.ToArray();

        using var first = await FftPlan.IRFftAsync(spec, [Rows, Cols]);
        Complex[] specAfter = spec.ToArray();
        using var second = await FftPlan.IRFftAsync(spec, [Rows, Cols]);

        for (int i = 0; i < specBefore.Length; i++)
        {
            await Assert.That((specAfter[i] - specBefore[i]).Magnitude).IsLessThan(1e-12);
        }

        double[] a = first.ToArray(), b = second.ToArray();
        for (int i = 0; i < x.Length; i++)
        {
            await Assert.That(Math.Abs(a[i] / (Rows * Cols) - x[i])).IsLessThan(1e-9);
            await Assert.That(Math.Abs(b[i] / (Rows * Cols) - x[i])).IsLessThan(1e-9);
        }
    }

    [Test]
    public async Task Fft_C2R_RepeatedExecute_GivesSameResult()
    {
        const int Rows = 4, Cols = 32;
        var rnd = new Random(11);
        double[] x = [.. Enumerable.Range(0, Rows * Cols).Select(_ => rnd.NextDouble())];
        using var real = new DeviceBuffer<double>(x.Length);
        real.CopyFrom(x);
        using var spec = await FftPlan.RFftAsync(real, [Rows, Cols]);
        using var output = new DeviceBuffer<double>(x.Length);

        await using var fft = new FftPlan([Rows, Cols], options: new FftOptions { FftType = FftType.C2R }, doublePrecision: true);
        fft.ResetOperand(spec.PointerAsInt, output.PointerAsInt);
        await fft.PlanAsync();
        await fft.ExecuteAsync(FftDirection.Inverse);
        await fft.SynchronizeAsync();
        double[] first = output.ToArray();
        await fft.ExecuteAsync(FftDirection.Inverse);
        await fft.SynchronizeAsync();
        double[] second = output.ToArray();

        for (int i = 0; i < x.Length; i++)
        {
            await Assert.That(Math.Abs(second[i] - first[i])).IsLessThan(1e-9);
        }
    }

    // ── Fft.ReleaseOperands (release_operands, #146) ─────────────────────────

    [Test]
    public async Task Fft_ExecuteWithoutOperands_Throws()
    {
        await using var fft = new FftPlan([64]);
        fft.Plan();
        await Assert.That(() => fft.Execute()).Throws<InvalidOperationException>();
    }

    [Test]
    public async Task Fft_ReleaseOperands_KeepsPlan_AndIsRepeatable()
    {
        const int Rows = 4, Cols = 16;
        var rnd = new Random(21);
        double[] x = [.. Enumerable.Range(0, Rows * Cols).Select(_ => rnd.NextDouble())];
        using var real = new DeviceBuffer<double>(x.Length);
        real.CopyFrom(x);
        using var spec = await FftPlan.RFftAsync(real, [Rows, Cols]);
        using var output = new DeviceBuffer<double>(x.Length);

        await using var fft = new FftPlan([Rows, Cols], options: new FftOptions { FftType = FftType.C2R, Blocking = true }, doublePrecision: true);
        fft.ReleaseOperands(); // nothing set yet: no-op
        fft.Plan();
        fft.ResetOperand(spec.PointerAsInt, output.PointerAsInt);
        fft.Execute(FftDirection.Inverse);
        double[] first = output.ToArray();

        fft.ReleaseOperands();
        fft.ReleaseOperands(); // repeated: no-op
        await Assert.That(() => fft.Execute(FftDirection.Inverse)).Throws<InvalidOperationException>();

        output.Clear();
        fft.ResetOperand(spec.PointerAsInt, output.PointerAsInt);
        fft.Execute(FftDirection.Inverse);
        double[] second = output.ToArray();
        for (int i = 0; i < x.Length; i++)
        {
            await Assert.That(Math.Abs(second[i] - first[i])).IsLessThan(1e-12);
            await Assert.That(Math.Abs(first[i] / (Rows * Cols) - x[i])).IsLessThan(1e-9);
        }
    }

    // ── FftPlanCache (#144) ─────────────────────────────────────────────────

    private static Complex[] NaiveDft(Complex[] x)
    {
        var y = new Complex[x.Length];
        for (int k = 0; k < x.Length; k++)
        {
            for (int j = 0; j < x.Length; j++)
            {
                y[k] += x[j] * Complex.FromPolarCoordinates(1, -2 * Math.PI * j * k / x.Length);
            }
        }

        return y;
    }

    [Test]
    [NotInParallel("fft-plan-cache")]
    public async Task FftPlanCache_RepeatedOneShotCalls_ReusePlan_AndStayCorrect()
    {
        const int N = 50; // a size no other test uses, so the cache entry is ours
        var rnd = new Random(31);
        FftPlanCache.Clear();
        for (int round = 0; round < 4; round++)
        {
            Complex[] x = [.. Enumerable.Range(0, N).Select(_ => new Complex(rnd.NextDouble(), rnd.NextDouble()))];
            using var input = new DeviceBuffer<Complex>(N);
            input.CopyFrom(x);
            using var output = await FftPlan.FftAsync(input, [N]);
            Complex[] got = output.ToArray(), want = NaiveDft(x);
            for (int k = 0; k < N; k++)
            {
                await Assert.That((got[k] - want[k]).Magnitude).IsLessThan(1e-9);
            }
        }

        await Assert.That(FftPlanCache.Hits).IsGreaterThanOrEqualTo(3L);
        await Assert.That(FftPlanCache.Count).IsGreaterThanOrEqualTo(1);
    }

    [Test]
    [NotInParallel("fft-plan-cache")]
    public async Task FftPlanCache_ConcurrentCalls_AndExternalStream_AreCorrect()
    {
        const int Rows = 6, Cols = 20;
        var rnd = new Random(41);
        double[][] signals = [.. Enumerable.Range(0, 8).Select(_ => Enumerable.Range(0, Rows * Cols).Select(_ => rnd.NextDouble()).ToArray())];

        async Task<double> RoundTripError(double[] x, CudaStream? stream)
        {
            using var real = new DeviceBuffer<double>(x.Length);
            real.CopyFrom(x);
            using var spec = await FftPlan.RFftAsync(real, [Rows, Cols], stream: stream);
            using var back = await FftPlan.IRFftAsync(spec, [Rows, Cols], stream: stream);
            double[] y = back.ToArray();
            return y.Select((v, i) => Math.Abs(v / (Rows * Cols) - x[i])).Max();
        }

        double[] errors = await Task.WhenAll(signals.Select(s => Task.Run(() => RoundTripError(s, null))));
        foreach (double e in errors)
        {
            await Assert.That(e).IsLessThan(1e-9);
        }

        using var external = new CudaStream();
        await Assert.That(await RoundTripError(signals[0], external)).IsLessThan(1e-9);
        await Assert.That(FftPlanCache.Count).IsLessThanOrEqualTo(FftPlanCache.MaxEntries);
    }

    [Test]
    [NotInParallel("fft-plan-cache")]
    public async Task FftPlanCache_Disabled_DoesNotCache()
    {
        bool previous = FftPlanCache.Enabled;
        FftPlanCache.Enabled = false; // first, so no plan is returned between Clear and the assertions
        FftPlanCache.Clear();
        try
        {
            using var input = new DeviceBuffer<Complex>(36);
            input.Clear();
            using var a = await FftPlan.FftAsync(input, [36]);
            using var b = await FftPlan.FftAsync(input, [36]);
            await Assert.That(FftPlanCache.Count).IsEqualTo(0);
            await Assert.That(FftPlanCache.Hits).IsEqualTo(0L);
        }
        finally
        {
            FftPlanCache.Enabled = previous;
        }
    }

    // ── TensorContraction strides / result layout (#145) ────────────────────

    // Reference D[m,n] = sum_k A[m,k] B[k,n] for column-major packed A (M x K) and B (K x N).
    private static float[,] Product(float[] a, float[] b, int m, int n, int k)
    {
        var d = new float[m, n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                for (int p = 0; p < k; p++)
                {
                    d[i, j] += a[i + m * p] * b[p + k * j];
                }
            }
        }

        return d;
    }

    private static async Task<float[]> ContractAsync(
        float[] a, long[] extA, float[] b, long[] extB, long[] extD, int[] modeD,
        TensorContractionOptions options, long resultLength, float fill = 0)
    {
        using var dA = new DeviceBuffer<float>(a.Length);
        using var dB = new DeviceBuffer<float>(b.Length);
        using var dD = new DeviceBuffer<float>(resultLength);
        dA.CopyFrom(a);
        dB.CopyFrom(b);
        dD.CopyFrom([.. Enumerable.Repeat(fill, (int)resultLength)]);
        options.Blocking = true;
        using var tc = new TensorContraction(
            extA, [0, 2], extB, [2, 1], extD, modeD, extD, modeD, options: options);
        await tc.PlanAsync();
        await tc.ExecuteAsync(dA, dB, dD, dD, 1.0, 0.0);
        return dD.ToArray();
    }

    [Test]
    public async Task TensorContraction_ResultStrides_WriteRowMajorAndPaddedOutput()
    {
        const int M = 5, N = 3, K = 4;
        var rnd = new Random(51);
        float[] a = [.. Enumerable.Range(0, M * K).Select(_ => (float)rnd.NextDouble())];
        float[] b = [.. Enumerable.Range(0, K * N).Select(_ => (float)rnd.NextDouble())];
        float[,] want = Product(a, b, M, N, K);

        // Row-major result through strides [N, 1] ...
        float[] rowMajor = await ContractAsync(a, [M, K], b, [K, N], [M, N], [0, 1],
            new TensorContractionOptions { StridesC = [N, 1] }, M * N);
        // ... matches the packed result with permuted output modes (n, m).
        float[] permuted = await ContractAsync(a, [M, K], b, [K, N], [N, M], [1, 0],
            new TensorContractionOptions(), M * N);
        for (int i = 0; i < M; i++)
        {
            for (int j = 0; j < N; j++)
            {
                await Assert.That(Math.Abs(rowMajor[i * N + j] - want[i, j])).IsLessThan(1e-4f);
                await Assert.That(permuted[i * N + j]).IsEqualTo(rowMajor[i * N + j]);
            }
        }

        // Column-major with a padded leading dimension: the padding rows are untouched.
        const int Ld = M + 3;
        float[] padded = await ContractAsync(a, [M, K], b, [K, N], [M, N], [0, 1],
            new TensorContractionOptions { StridesC = [1, Ld] }, Ld * N, fill: -7f);
        for (int j = 0; j < N; j++)
        {
            for (int i = 0; i < Ld; i++)
            {
                float expected = i < M ? want[i, j] : -7f;
                await Assert.That(Math.Abs(padded[i + Ld * j] - expected)).IsLessThan(1e-4f);
            }
        }
    }

    [Test]
    public async Task TensorContraction_InputStrides_ReadSubTensor()
    {
        const int M = 4, N = 2, K = 3, LdA = 7;
        var rnd = new Random(61);
        float[] full = [.. Enumerable.Range(0, LdA * K).Select(_ => (float)rnd.NextDouble())];
        float[] b = [.. Enumerable.Range(0, K * N).Select(_ => (float)rnd.NextDouble())];
        float[] packedA = new float[M * K];
        for (int p = 0; p < K; p++)
        {
            for (int i = 0; i < M; i++)
            {
                packedA[i + M * p] = full[i + LdA * p]; // top M rows of the LdA x K matrix
            }
        }

        float[,] want = Product(packedA, b, M, N, K);
        float[] got = await ContractAsync(full, [M, K], b, [K, N], [M, N], [0, 1],
            new TensorContractionOptions { StridesA = [1, LdA] }, M * N);
        for (int i = 0; i < M; i++)
        {
            for (int j = 0; j < N; j++)
            {
                await Assert.That(Math.Abs(got[i + M * j] - want[i, j])).IsLessThan(1e-4f);
            }
        }
    }

    [Test]
    public async Task TensorContraction_InvalidStridesOrUndersizedBuffer_Throws()
    {
        await Assert.That(() => new TensorContraction(
            [4, 3], [0, 2], [3, 2], [2, 1], [4, 2], [0, 1], [4, 2], [0, 1],
            options: new TensorContractionOptions { StridesC = [1] })).Throws<ArgumentException>();

        using var tc = new TensorContraction(
            [4, 3], [0, 2], [3, 2], [2, 1], [4, 2], [0, 1], [4, 2], [0, 1],
            options: new TensorContractionOptions { StridesC = [1, 10] });
        tc.Plan();
        using var a = new DeviceBuffer<float>(12);
        using var b = new DeviceBuffer<float>(6);
        using var small = new DeviceBuffer<float>(8); // packed size, but the strided layout spans 1 + 3 + 10 = 14
        await Assert.That(async () => await tc.ExecuteAsync(a, b, small, small)).Throws<ArgumentException>();
    }

    // ── Complex tensor scalars (#131) ───────────────────────────────────────

    private static Complex[] RandomComplex(int n, int seed)
    {
        var rnd = new Random(seed);
        return [.. Enumerable.Range(0, n).Select(_ => new Complex(rnd.NextDouble() - 0.5, rnd.NextDouble() - 0.5))];
    }

    private static async Task AssertClose(Complex[] got, Complex[] want, double tol)
    {
        for (int i = 0; i < want.Length; i++)
        {
            await Assert.That((got[i] - want[i]).Magnitude).IsLessThan(tol);
        }
    }

    [Test]
    public async Task TensorContraction_ComplexScalars_Complex128AndComplex64()
    {
        const int M = 3, N = 4, K = 5;
        Complex[] a = RandomComplex(M * K, 71), b = RandomComplex(K * N, 72), c = RandomComplex(M * N, 73);
        var alpha = new Complex(1.5, -2);
        var beta = new Complex(0.25, 0.75);
        var want = new Complex[M * N];
        for (int i = 0; i < M; i++)
        {
            for (int j = 0; j < N; j++)
            {
                Complex s = 0;
                for (int p = 0; p < K; p++)
                {
                    s += a[i + M * p] * b[p + K * j];
                }

                want[i + M * j] = alpha * s + beta * c[i + M * j];
            }
        }

        // complex128
        using (var dA = new DeviceBuffer<Complex>(a.Length))
        using (var dB = new DeviceBuffer<Complex>(b.Length))
        using (var dC = new DeviceBuffer<Complex>(c.Length))
        {
            dA.CopyFrom(a); dB.CopyFrom(b); dC.CopyFrom(c);
            using var tc = new TensorContraction([M, K], [0, 2], [K, N], [2, 1], [M, N], [0, 1], [M, N], [0, 1], TensorDataType.Complex128);
            await tc.PlanAsync();
            await tc.ExecuteAsync(dA, dB, dC, dC, alpha, beta);
            await AssertClose(dC.ToArray(), want, 1e-12);
        }

        // complex64, held as interleaved floats
        static float[] Interleave(Complex[] z) => [.. z.SelectMany(v => new[] { (float)v.Real, (float)v.Imaginary })];
        using (var dA = new DeviceBuffer<float>(2 * a.Length))
        using (var dB = new DeviceBuffer<float>(2 * b.Length))
        using (var dC = new DeviceBuffer<float>(2 * c.Length))
        {
            dA.CopyFrom(Interleave(a)); dB.CopyFrom(Interleave(b)); dC.CopyFrom(Interleave(c));
            using var tc = new TensorContraction([M, K], [0, 2], [K, N], [2, 1], [M, N], [0, 1], [M, N], [0, 1], TensorDataType.Complex64);
            await tc.PlanAsync();
            await tc.ExecuteAsync(dA, dB, dC, dC, alpha, beta);
            float[] f = dC.ToArray();
            Complex[] got = [.. Enumerable.Range(0, M * N).Select(i => new Complex(f[2 * i], f[2 * i + 1]))];
            await AssertClose(got, want, 1e-4);
        }
    }

    [Test]
    public async Task TensorOperations_ComplexScalars_Complex128()
    {
        const int R = 3, S = 4;
        Complex[] a = RandomComplex(R * S, 81), c = RandomComplex(R * S, 82), e = RandomComplex(R * S, 83);
        var alpha = new Complex(0, 1);
        var beta = new Complex(2, -1);
        var gamma = new Complex(-0.5, 0.5);
        using var dA = new DeviceBuffer<Complex>(a.Length);
        using var dC = new DeviceBuffer<Complex>(c.Length);
        using var dE = new DeviceBuffer<Complex>(e.Length);
        using var dD = new DeviceBuffer<Complex>(R * S);
        dA.CopyFrom(a); dC.CopyFrom(c); dE.CopyFrom(e);
        var opts = new TensorContractionOptions { Blocking = true };

        // Permutation: B[s,r] = alpha * A[r,s]
        using (var perm = new TensorPermutation([R, S], [0, 1], [1, 0], TensorDataType.Complex128, options: opts))
        {
            await perm.ExecuteAsync(dA, dD, alpha);
            Complex[] got = dD.ToArray();
            Complex[] want = new Complex[R * S];
            for (int r = 0; r < R; r++)
            {
                for (int s = 0; s < S; s++)
                {
                    want[s + S * r] = alpha * a[r + R * s];
                }
            }

            await AssertClose(got, want, 1e-12);
        }

        // Element-wise binary: D = alpha*A + gamma*C
        using (var bin = new ElementwiseBinary([R, S], [0, 1], [R, S], [0, 1], [R, S], [0, 1], TensorDataType.Complex128, options: opts))
        {
            await bin.ExecuteAsync(dA, dC, dD, alpha, gamma);
            await AssertClose(dD.ToArray(), [.. a.Select((v, i) => alpha * v + gamma * c[i])], 1e-12);
        }

        // Element-wise trinary: D = alpha*A + beta*C + gamma*E
        using (var tri = new ElementwiseTrinary([R, S], [0, 1], [R, S], [0, 1], [R, S], [0, 1], [R, S], [0, 1], TensorDataType.Complex128, options: opts))
        {
            await tri.ExecuteAsync(dA, dC, dE, dD, alpha, beta, gamma);
            await AssertClose(dD.ToArray(), [.. a.Select((v, i) => alpha * v + beta * c[i] + gamma * e[i])], 1e-12);
        }

        // Reduction over s: D[r] = alpha * sum_s A[r,s] + beta * D[r]
        using var dR = new DeviceBuffer<Complex>(R);
        Complex[] d0 = RandomComplex(R, 84);
        dR.CopyFrom(d0);
        using (var red = new TensorReduction([R, S], [0, 1], [R], [0], TensorDataType.Complex128, options: opts))
        {
            await red.ExecuteAsync(dA, dR, alpha, beta);
            Complex[] want = [.. Enumerable.Range(0, R).Select(r => alpha * Enumerable.Range(0, S).Aggregate(Complex.Zero, (s, j) => s + a[r + R * j]) + beta * d0[r])];
            await AssertClose(dR.ToArray(), want, 1e-12);
        }
    }

    [Test]
    public async Task TensorOperations_ImaginaryScalarOnRealData_Throws()
    {
        using var perm = new TensorPermutation([2, 3], [0, 1], [1, 0]);
        using var a = new DeviceBuffer<float>(6);
        using var b = new DeviceBuffer<float>(6);
        await Assert.That(async () => await perm.ExecuteAsync(a, b, new Complex(1, 1))).Throws<ArgumentException>();

        // A complex scalar with a zero imaginary part is fine on real data.
        a.CopyFrom([1f, 2, 3, 4, 5, 6]);
        await perm.ExecuteAsync(a, b, new Complex(2, 0));
        await perm.SynchronizeAsync();
        await Assert.That(b.ToArray()[0]).IsEqualTo(2f);
    }

    // ── FFT LTO callbacks (#112) ─────────────────────────────────────────────

    // C++ linkage here, extern "C" in the epilog: Compile's wrapper handles both.
    private const string ScaleProlog = """
        __device__ cufftDoubleComplex scale_prolog(void* dataIn, unsigned long long offset, void* callerInfo, void* sharedPtr)
        {
            cufftDoubleComplex v = ((cufftDoubleComplex*)dataIn)[offset];
            v.x *= 2.0; v.y *= 2.0;
            return v;
        }
        """;

    // Multiplies each output element by the double that callerInfo points to.
    private const string CallerInfoEpilog = """
        extern "C" __device__ void info_epilog(void* dataOut, unsigned long long offset, cufftDoubleComplex element, void* callerInfo, void* sharedPtr)
        {
            double s = *(double*)callerInfo;
            element.x *= s; element.y *= s;
            ((cufftDoubleComplex*)dataOut)[offset] = element;
        }
        """;

    [Test]
    [NotInParallel("fft-plan-cache")]
    public async Task FftCallbacks_PrologAndEpilog_ApplyAndBypassPlanCache()
    {
        const int N = 40;
        Complex[] x = RandomComplex(N, 91);
        Complex[] plain = NaiveDft(x);
        using var input = new DeviceBuffer<Complex>(N);
        input.CopyFrom(x);
        using var scale = new DeviceBuffer<double>(1);
        scale.CopyFrom([-3.0]);

        var prolog = FftCallback.Compile(ScaleProlog, "scale_prolog", CuFftCallbackType.LoadComplexDouble);
        var epilog = FftCallback.Compile(CallerInfoEpilog, "info_epilog", CuFftCallbackType.StoreComplexDouble, scale.PointerAsInt);
        await Assert.That(prolog.LtoIr.Length).IsGreaterThan(0);

        // Prolog only (twice: a cached plain plan must never be used for it), then epilog with caller info, then both.
        for (int round = 0; round < 2; round++)
        {
            using var y = await FftPlan.FftAsync(input, [N], options: new FftOptions { Prolog = prolog });
            await AssertClose(y.ToArray(), [.. plain.Select(v => 2 * v)], 1e-9);
        }

        using (var y = await FftPlan.FftAsync(input, [N], options: new FftOptions { Epilog = epilog }))
        {
            await AssertClose(y.ToArray(), [.. plain.Select(v => -3 * v)], 1e-9);
        }

        using (var y = await FftPlan.FftAsync(input, [N], options: new FftOptions { Prolog = prolog, Epilog = epilog }))
        {
            await AssertClose(y.ToArray(), [.. plain.Select(v => -6 * v)], 1e-9);
        }

        // And a plain transform of the same problem is unaffected.
        using (var y = await FftPlan.FftAsync(input, [N]))
        {
            await AssertClose(y.ToArray(), plain, 1e-9);
        }
    }

    [Test]
    public async Task FftCallbacks_RealPrologAndRealEpilog_SinglePrecision()
    {
        // R2C with a real prolog (Hann window), then C2R with a real epilog (divide by N).
        const int N = 32;
        const string window = """
            extern "C" __device__ cufftReal hann(void* dataIn, unsigned long long offset, void* callerInfo, void* sharedPtr)
            {
                const float pi = 3.14159265358979f;
                float w = 0.5f - 0.5f * cosf(2.0f * pi * (float)offset / 32.0f);
                return ((cufftReal*)dataIn)[offset] * w;
            }
            """;
        const string normalize = """
            extern "C" __device__ void normalize(void* dataOut, unsigned long long offset, cufftReal element, void* callerInfo, void* sharedPtr)
            {
                ((cufftReal*)dataOut)[offset] = element / 32.0f;
            }
            """;

        var rnd = new Random(93);
        float[] x = [.. Enumerable.Range(0, N).Select(_ => (float)rnd.NextDouble())];
        float[] windowed = [.. x.Select((v, i) => v * (float)(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / N)))];
        using var input = new DeviceBuffer<float>(N);
        input.CopyFrom(x);

        using var spec = await FftPlan.RFftAsync(input, [N], options: new FftOptions { Prolog = FftCallback.Compile(window, "hann", CuFftCallbackType.LoadReal) });
        using var back = await FftPlan.IRFftAsync(spec, [N], options: new FftOptions { Epilog = FftCallback.Compile(normalize, "normalize", CuFftCallbackType.StoreReal) });
        float[] got = back.ToArray();
        for (int i = 0; i < N; i++)
        {
            await Assert.That(Math.Abs(got[i] - windowed[i])).IsLessThan(1e-5f);
        }
    }

    [Test]
    public async Task FftCallback_CompileError_ThrowsWithLog()
    {
        var ex = await Assert.That(() => FftCallback.Compile("__device__ int broken( {", "broken", CuFftCallbackType.LoadComplex))
            .Throws<NvrtcException>();
        await Assert.That(ex!.Message).Contains("broken");
    }

    [Test]
    public async Task FftCallback_WrongKindForTransform_Throws()
    {
        // A single-precision complex prolog attached to a double-precision C2C plan.
        var prolog = FftCallback.Compile(
            "__device__ cufftComplex id(void* d, unsigned long long o, void* i, void* s) { return ((cufftComplex*)d)[o]; }",
            "id", CuFftCallbackType.LoadComplex);
        await using var fft = new FftPlan([16], options: new FftOptions { Prolog = prolog }, doublePrecision: true);
        await Assert.That(() => fft.Plan()).Throws<ArgumentException>();
    }

    [Test]
    public async Task FftCallback_FromRawLtoIr_WithCanonicalName()
    {
        // LTO-IR built outside FftCallback.Compile must define the canonical symbol itself.
        string source = FftCallback.Prelude + """
            __device__ cufftComplex cufftJITCallbackLoadComplex(void* d, unsigned long long o, void* info, void* s)
            {
                cufftComplex v = ((cufftComplex*)d)[o];
                v.x = -v.x; v.y = -v.y;
                return v;
            }
            """;
        var (major, minor) = CudaDevice.GetCurrent().ComputeCapability;
        byte[] ltoIr = NvrtcNative.CompileToLtoIr(source, "raw.cu", ["-dlto", "-rdc=true", $"-arch=compute_{major}{minor}"]);
        var prolog = new FftCallback(ltoIr, CuFftCallbackType.LoadComplex);
        await Assert.That(prolog.SymbolName).IsEqualTo("cufftJITCallbackLoadComplex");

        const int N = 8;
        float[] delta = new float[2 * N];
        delta[0] = 1; // complex64 delta, interleaved
        using var buffer = new DeviceBuffer<float>(2 * N);
        using var output = new DeviceBuffer<float>(2 * N);
        buffer.CopyFrom(delta);
        await using var fft = new FftPlan([N], options: new FftOptions { Prolog = prolog, Blocking = true });
        fft.Plan();
        fft.ResetOperand(buffer.PointerAsInt, output.PointerAsInt);
        fft.Execute();
        float[] got = output.ToArray();
        for (int k = 0; k < N; k++)
        {
            await Assert.That(got[2 * k]).IsEqualTo(-1f);
            await Assert.That(got[2 * k + 1]).IsEqualTo(0f);
        }
    }

    // ── Fft.EstimateWorkspaceSize (nvmath.fft.estimate_workspace_size) ──────

    [Test]
    [Arguments(FftType.C2C, false)]
    [Arguments(FftType.R2C, true)]
    [Arguments(FftType.C2R, false)]
    public async Task Fft_EstimateWorkspaceSize_MatchesPlannedWorkspace(FftType type, bool doublePrecision)
    {
        long[] shape = [16, 96, 80];
        int[] axes = [1, 2];
        var options = new FftOptions { FftType = type };

        ulong estimate = FftPlan.EstimateWorkspaceSize(shape, axes, options, doublePrecision);
        await using var fft = new FftPlan(shape, axes, options, doublePrecision: doublePrecision);
        await Assert.That(fft.WorkspaceSize).IsEqualTo(0UL);
        fft.Plan();

        await Assert.That(estimate).IsEqualTo(fft.WorkspaceSize);
    }

    // ── Matmul.ExportAlgorithm / ImportAlgorithm (Algorithm.as_numpy / from_numpy) ──

    [Test]
    public async Task Matmul_ExportedAlgorithm_ImportsAndGivesSameResult()
    {
        const int M = 64, N = 48, K = 32;
        var rnd = new Random(3);
        float[] a = [.. Enumerable.Range(0, M * K).Select(_ => (float)rnd.NextDouble())];
        float[] b = [.. Enumerable.Range(0, K * N).Select(_ => (float)rnd.NextDouble())];
        using var dA = new DeviceBuffer<float>(a.Length);
        using var dB = new DeviceBuffer<float>(b.Length);
        using var dC = new DeviceBuffer<float>(M * N);
        using var dD1 = new DeviceBuffer<float>(M * N);
        using var dD2 = new DeviceBuffer<float>(M * N);
        dA.CopyFrom(a);
        dB.CopyFrom(b);
        dC.Clear();

        byte[] saved;
        using (var tuned = new Matmul(M, N, K, options: new MatmulOptions { Blocking = true }))
        {
            tuned.Plan(new MatmulPlanPreferences { RequestedAlgoCount = 4 });
            tuned.Autotune(dA.PointerAsInt, dB.PointerAsInt, dC.PointerAsInt, dD1.PointerAsInt);
            tuned.Execute(dA.PointerAsInt, dB.PointerAsInt, dC.PointerAsInt, dD1.PointerAsInt);
            saved = tuned.ExportAlgorithm();
        }

        await Assert.That(saved.Length).IsEqualTo(80);

        // No Plan(): the imported algorithm replaces the heuristic.
        using var restored = new Matmul(M, N, K, options: new MatmulOptions { Blocking = true });
        restored.ImportAlgorithm(saved);
        await Assert.That(restored.AlgorithmCount).IsEqualTo(1);
        restored.Execute(dA.PointerAsInt, dB.PointerAsInt, dC.PointerAsInt, dD2.PointerAsInt);
        await Assert.That(restored.ExportAlgorithm().AsSpan(16).SequenceEqual(saved.AsSpan(16))).IsTrue();

        float[] d1 = dD1.ToArray(), d2 = dD2.ToArray();
        for (int i = 0; i < d1.Length; i++)
        {
            await Assert.That(d2[i]).IsEqualTo(d1[i]);
        }
    }

    [Test]
    public async Task Matmul_ImportAlgorithm_RejectsMalformedBlob()
    {
        using var matmul = new Matmul(8, 8, 8);
        await Assert.That(() => matmul.ImportAlgorithm(new byte[80])).Throws<ArgumentException>();
        await Assert.That(() => matmul.ImportAlgorithm(new byte[12])).Throws<ArgumentException>();
        await Assert.That(() => matmul.ExportAlgorithm()).Throws<InvalidOperationException>();
    }

    // ── DenseDirectSolver (nvmath.linalg.DirectSolver) ──────────────────────

    private static double[] RandomMatrix(int n, int seed, bool spd)
    {
        var rnd = new Random(seed);
        double[] m = [.. Enumerable.Range(0, n * n).Select(_ => rnd.NextDouble() - 0.5)];
        if (!spd)
        {
            for (int i = 0; i < n; i++)
            {
                m[i * n + i] += n; // diagonally dominant: well conditioned
            }

            return m;
        }

        // A = M^T M + n I (column-major)
        double[] a = new double[n * n];
        for (int c = 0; c < n; c++)
        {
            for (int r = 0; r < n; r++)
            {
                double s = r == c ? n : 0;
                for (int k = 0; k < n; k++)
                {
                    s += m[r * n + k] * m[c * n + k];
                }

                a[c * n + r] = s;
            }
        }

        return a;
    }

    private static double[] MultiplyColumnMajor(double[] a, double[] x, int n, int nrhs, bool transpose = false)
    {
        double[] b = new double[n * nrhs];
        for (int j = 0; j < nrhs; j++)
        {
            for (int r = 0; r < n; r++)
            {
                double s = 0;
                for (int k = 0; k < n; k++)
                {
                    s += (transpose ? a[r * n + k] : a[k * n + r]) * x[j * n + k];
                }

                b[j * n + r] = s;
            }
        }

        return b;
    }

    [Test]
    [Arguments(DenseMatrixStructure.General, false)]
    [Arguments(DenseMatrixStructure.General, true)]
    [Arguments(DenseMatrixStructure.PositiveDefinite, false)]
    public async Task DenseDirectSolver_Double_FactorOnceSolveMany(DenseMatrixStructure structure, bool transpose)
    {
        const int N = 24, Nrhs = 3;
        double[] a = RandomMatrix(N, 5, structure == DenseMatrixStructure.PositiveDefinite);
        using var dA = new DeviceBuffer<double>(a.Length);
        dA.CopyFrom(a);

        await using var solver = new DenseDirectSolver<double>(dA, N, structure);
        await solver.FactorizeAsync();
        await Assert.That(solver.IsFactorized).IsTrue();

        for (int round = 0; round < 3; round++)
        {
            var rnd = new Random(100 + round);
            double[] x = [.. Enumerable.Range(0, N * Nrhs).Select(_ => rnd.NextDouble())];
            using var dB = new DeviceBuffer<double>(x.Length);
            dB.CopyFrom(MultiplyColumnMajor(a, x, N, Nrhs, transpose));
            await solver.SolveAsync(dB, Nrhs, transpose);
            double[] got = dB.ToArray();
            for (int i = 0; i < x.Length; i++)
            {
                await Assert.That(Math.Abs(got[i] - x[i])).IsLessThan(1e-9);
            }
        }

        // The caller's matrix is not modified.
        double[] after = dA.ToArray();
        await Assert.That(after.SequenceEqual(a)).IsTrue();
    }

    [Test]
    public async Task DenseDirectSolver_Float_SetMatrixAndRefactorize()
    {
        const int N = 16;
        double[] a1 = RandomMatrix(N, 1, spd: false), a2 = RandomMatrix(N, 2, spd: false);
        double[] x = [.. Enumerable.Range(0, N).Select(i => 1.0 + i * 0.1)];
        using var dA = new DeviceBuffer<float>(N * N);
        dA.CopyFrom([.. a1.Select(v => (float)v)]);
        using var solver = new DenseDirectSolver<float>(dA, N);
        solver.Factorize();

        dA.CopyFrom([.. a2.Select(v => (float)v)]);
        solver.SetMatrix(dA);
        await Assert.That(solver.IsFactorized).IsFalse();
        using var dB = new DeviceBuffer<float>(N);
        dB.CopyFrom([.. MultiplyColumnMajor(a2, x, N, 1).Select(v => (float)v)]);
        await Assert.That(() => solver.Solve(dB)).Throws<InvalidOperationException>();

        solver.Factorize();
        solver.Solve(dB);
        float[] got = dB.ToArray();
        for (int i = 0; i < N; i++)
        {
            await Assert.That(Math.Abs(got[i] - x[i])).IsLessThan(1e-3);
        }
    }

    [Test]
    [Arguments(false)]
    [Arguments(true)]
    public async Task DenseDirectSolver_Complex_Solves(bool positiveDefinite)
    {
        const int N = 12;
        var rnd = new Random(9);
        Complex[] m = [.. Enumerable.Range(0, N * N).Select(_ => new Complex(rnd.NextDouble() - 0.5, rnd.NextDouble() - 0.5))];
        Complex[] a = new Complex[N * N];
        for (int c = 0; c < N; c++)
        {
            for (int r = 0; r < N; r++)
            {
                if (positiveDefinite)
                {
                    // A = M^H M + n I is Hermitian positive definite.
                    Complex s = r == c ? N : 0;
                    for (int k = 0; k < N; k++)
                    {
                        s += Complex.Conjugate(m[r * N + k]) * m[c * N + k];
                    }

                    a[c * N + r] = s;
                }
                else
                {
                    a[c * N + r] = m[c * N + r] + (r == c ? N : 0);
                }
            }
        }

        Complex[] x = [.. Enumerable.Range(0, N).Select(i => new Complex(i, -0.5 * i))];
        Complex[] b = new Complex[N];
        for (int r = 0; r < N; r++)
        {
            for (int k = 0; k < N; k++)
            {
                b[r] += a[k * N + r] * x[k];
            }
        }

        using var dA = new DeviceBuffer<Complex>(a.Length);
        using var dB = new DeviceBuffer<Complex>(N);
        dA.CopyFrom(a);
        dB.CopyFrom(b);
        using var solver = new DenseDirectSolver<Complex>(dA, N,
            positiveDefinite ? DenseMatrixStructure.PositiveDefinite : DenseMatrixStructure.General);
        solver.Factorize();
        solver.Solve(dB);
        Complex[] got = dB.ToArray();
        for (int i = 0; i < N; i++)
        {
            await Assert.That((got[i] - x[i]).Magnitude).IsLessThan(1e-9);
        }
    }

    [Test]
    public async Task DenseDirectSolver_SingularOrIndefinite_Throws()
    {
        const int N = 4;
        using var zero = new DeviceBuffer<double>(N * N);
        zero.Clear();
        using var lu = new DenseDirectSolver<double>(zero, N);
        await Assert.That(() => lu.Factorize()).Throws<InvalidOperationException>();
        await Assert.That(lu.IsFactorized).IsFalse();

        using var negative = new DeviceBuffer<double>(N * N);
        double[] diag = new double[N * N];
        for (int i = 0; i < N; i++)
        {
            diag[i * N + i] = -1;
        }

        negative.CopyFrom(diag);
        using var chol = new DenseDirectSolver<double>(negative, N, DenseMatrixStructure.PositiveDefinite);
        await Assert.That(() => chol.Factorize()).Throws<InvalidOperationException>();
    }
}
