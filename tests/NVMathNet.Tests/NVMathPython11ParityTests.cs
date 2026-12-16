// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;
using NVMathNet.Interop;
using NVMathNet.Solver;
using NVMathNet.Sparse;

namespace NVMathNet.Tests;

/// <summary>
/// Features mirrored from nvmath-python 1.1: the dense direct solver's factorisation choice (Cholesky / Bunch-Kaufman /
/// LU), upper or lower triangle, status without exceptions and workspace release; padded right-hand sides for the
/// sparse direct solver; and cuDSS 1.x loading. Requires a CUDA-capable GPU (and cuDSS for the sparse tests).
/// </summary>
public sealed class NVMathPython11ParityTests
{
    // Column-major symmetric matrix that is indefinite but well conditioned: (M + Mᵀ)/2 with ±n on the diagonal.
    private static double[] SymmetricIndefinite(int n, int seed)
    {
        var rnd = new Random(seed);
        double[] m = [.. Enumerable.Range(0, n * n).Select(_ => rnd.NextDouble() - 0.5)];
        double[] a = new double[n * n];
        for (int c = 0; c < n; c++)
        {
            for (int r = 0; r < n; r++)
            {
                a[c * n + r] = 0.5 * (m[c * n + r] + m[r * n + c]) + (r == c ? (r % 2 == 0 ? n : -n) : 0);
            }
        }

        return a;
    }

    // Column-major symmetric positive-definite matrix: Mᵀ·M + n·I.
    private static double[] Spd(int n, int seed)
    {
        var rnd = new Random(seed);
        double[] m = [.. Enumerable.Range(0, n * n).Select(_ => rnd.NextDouble() - 0.5)];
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

    private static T[] Multiply<T>(T[] a, T[] x, int n, int nrhs) where T : INumberBase<T>
    {
        var b = new T[n * nrhs];
        for (int j = 0; j < nrhs; j++)
        {
            for (int r = 0; r < n; r++)
            {
                T s = T.Zero;
                for (int k = 0; k < n; k++)
                {
                    s += a[k * n + r] * x[j * n + k];
                }

                b[j * n + r] = s;
            }
        }

        return b;
    }

    // Overwrites the triangle the solver must not read with NaN, so reading it would poison the result.
    private static T[] PoisonOtherTriangle<T>(T[] a, int n, bool upper, T poison)
    {
        T[] copy = (T[])a.Clone();
        for (int c = 0; c < n; c++)
        {
            for (int r = 0; r < n; r++)
            {
                if (upper ? r > c : r < c)
                {
                    copy[c * n + r] = poison;
                }
            }
        }

        return copy;
    }

    // ── DenseDirectSolver: Bunch-Kaufman, upper/lower ────────────────────────

    [Test]
    [Arguments(false, false)]
    [Arguments(true, false)]
    [Arguments(false, true)]
    [Arguments(true, true)]
    public async Task DenseDirectSolver_Double_SymmetricIndefinite_ReadsOnlyOneTriangle(bool upper, bool transpose)
    {
        const int N = 32, Nrhs = 3;
        double[] a = SymmetricIndefinite(N, 3);
        using var dA = new DeviceBuffer<double>(a.Length);
        dA.CopyFrom(PoisonOtherTriangle(a, N, upper, double.NaN));

        await using var solver = new DenseDirectSolver<double>(dA, N, DenseMatrixStructure.SymmetricIndefinite, upper);
        await Assert.That(solver.Upper).IsEqualTo(upper);
        DenseFactorizeInfo info = await solver.TryFactorizeAsync();
        await Assert.That(info.IsSuccess).IsTrue();
        await Assert.That(info.Message).IsNull();

        for (int round = 0; round < 2; round++)
        {
            var rnd = new Random(40 + round);
            double[] x = [.. Enumerable.Range(0, N * Nrhs).Select(_ => rnd.NextDouble() - 0.5)];
            using var dB = new DeviceBuffer<double>(x.Length);
            dB.CopyFrom(Multiply(a, x, N, Nrhs));
            await solver.SolveAsync(dB, Nrhs, transpose);
            double[] got = dB.ToArray();
            for (int i = 0; i < x.Length; i++)
            {
                await Assert.That(Math.Abs(got[i] - x[i])).IsLessThan(1e-9);
            }
        }
    }

    [Test]
    public async Task DenseDirectSolver_Float_SymmetricIndefinite_Solves()
    {
        const int N = 20;
        double[] a = SymmetricIndefinite(N, 11);
        double[] x = [.. Enumerable.Range(0, N).Select(i => 1.0 - i * 0.05)];
        using var dA = new DeviceBuffer<float>(a.Length);
        dA.CopyFrom([.. a.Select(v => (float)v)]);
        using var solver = new DenseDirectSolver<float>(dA, N, DenseMatrixStructure.SymmetricIndefinite);
        solver.Factorize();

        using var dB = new DeviceBuffer<float>(N);
        dB.CopyFrom([.. Multiply(a, x, N, 1).Select(v => (float)v)]);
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
    public async Task DenseDirectSolver_Complex_SymmetricIndefinite_Solves(bool upper)
    {
        // Complex symmetric (Aᵀ = A, not Hermitian), indefinite real part on the diagonal.
        const int N = 16, Nrhs = 2;
        var rnd = new Random(21);
        var a = new Complex[N * N];
        for (int c = 0; c < N; c++)
        {
            for (int r = 0; r <= c; r++)
            {
                var v = new Complex(rnd.NextDouble() - 0.5, rnd.NextDouble() - 0.5);
                if (r == c)
                {
                    v += c % 2 == 0 ? N : -N;
                }

                a[c * N + r] = v;
                a[r * N + c] = v;
            }
        }

        Complex[] x = [.. Enumerable.Range(0, N * Nrhs).Select(_ => new Complex(rnd.NextDouble(), rnd.NextDouble()))];
        using var dA = new DeviceBuffer<Complex>(a.Length);
        dA.CopyFrom(PoisonOtherTriangle(a, N, upper, new Complex(double.NaN, double.NaN)));
        using var solver = new DenseDirectSolver<Complex>(dA, N, DenseMatrixStructure.SymmetricIndefinite, upper);
        solver.Factorize();

        using var dB = new DeviceBuffer<Complex>(x.Length);
        dB.CopyFrom(Multiply(a, x, N, Nrhs));
        solver.Solve(dB, Nrhs);
        Complex[] got = dB.ToArray();
        for (int i = 0; i < x.Length; i++)
        {
            await Assert.That(Complex.Abs(got[i] - x[i])).IsLessThan(1e-9);
        }
    }

    [Test]
    public async Task DenseDirectSolver_PositiveDefinite_UpperTriangle()
    {
        const int N = 24;
        double[] a = Spd(N, 8);
        double[] x = [.. Enumerable.Range(0, N).Select(i => Math.Cos(i))];
        using var dA = new DeviceBuffer<double>(a.Length);
        dA.CopyFrom(PoisonOtherTriangle(a, N, upper: true, double.NaN));
        using var solver = new DenseDirectSolver<double>(dA, N, DenseMatrixStructure.PositiveDefinite, upper: true);
        solver.Factorize();

        using var dB = new DeviceBuffer<double>(N);
        dB.CopyFrom(Multiply(a, x, N, 1));
        solver.Solve(dB);
        double[] got = dB.ToArray();
        for (int i = 0; i < N; i++)
        {
            await Assert.That(Math.Abs(got[i] - x[i])).IsLessThan(1e-9);
        }
    }

    [Test]
    public async Task DenseDirectSolver_General_IgnoresUpper()
    {
        using var dA = new DeviceBuffer<double>(4);
        dA.CopyFrom([2.0, 0.0, 0.0, 2.0]);
        using var solver = new DenseDirectSolver<double>(dA, 2, DenseMatrixStructure.General, upper: true);
        await Assert.That(solver.Upper).IsFalse();
    }

    // ── DenseDirectSolver: status without exceptions (FactorizeInfo) ─────────

    [Test]
    public async Task DenseDirectSolver_TryFactorize_ReportsIndefiniteForCholesky_BunchKaufmanSucceeds()
    {
        const int N = 12;
        double[] a = SymmetricIndefinite(N, 5);
        using var dA = new DeviceBuffer<double>(a.Length);
        dA.CopyFrom(a);

        using (var chol = new DenseDirectSolver<double>(dA, N, DenseMatrixStructure.PositiveDefinite))
        {
            DenseFactorizeInfo info = chol.TryFactorize();
            await Assert.That(info.IsSuccess).IsFalse();
            await Assert.That(info.Info).IsGreaterThan(0);
            await Assert.That(info.Structure).IsEqualTo(DenseMatrixStructure.PositiveDefinite);
            await Assert.That(info.Message!).Contains("not positive definite");
            await Assert.That(chol.IsFactorized).IsFalse();
            await Assert.That(() => chol.Factorize()).Throws<InvalidOperationException>();
        }

        using var bk = new DenseDirectSolver<double>(dA, N, DenseMatrixStructure.SymmetricIndefinite);
        await Assert.That(bk.TryFactorize().IsSuccess).IsTrue();
        await Assert.That(bk.IsFactorized).IsTrue();
    }

    [Test]
    [Arguments(DenseMatrixStructure.General)]
    [Arguments(DenseMatrixStructure.SymmetricIndefinite)]
    public async Task DenseDirectSolver_TryFactorize_ReportsSingular(DenseMatrixStructure structure)
    {
        // Symmetric and singular: the last row and column are zero.
        const int N = 4;
        double[] a =
        [
            4, 1, 0, 0,
            1, 3, 0, 0,
            0, 0, -2, 0,
            0, 0, 0, 0,
        ];
        using var dA = new DeviceBuffer<double>(a.Length);
        dA.CopyFrom(a);
        using var solver = new DenseDirectSolver<double>(dA, N, structure);
        DenseFactorizeInfo info = await solver.TryFactorizeAsync();
        await Assert.That(info.IsSuccess).IsFalse();
        await Assert.That(info.Info).IsEqualTo(N);
        await Assert.That(info.Message!).Contains("singular");
        await Assert.That(solver.IsFactorized).IsFalse();
        using var dB = new DeviceBuffer<double>(N);
        await Assert.That(() => solver.Solve(dB)).Throws<InvalidOperationException>();
    }

    // ── DenseDirectSolver: release_workspace ─────────────────────────────────

    [Test]
    [Arguments(DenseMatrixStructure.General)]
    [Arguments(DenseMatrixStructure.PositiveDefinite)]
    [Arguments(DenseMatrixStructure.SymmetricIndefinite)]
    public async Task DenseDirectSolver_ReleaseWorkspace_KeepsWorking(DenseMatrixStructure structure)
    {
        const int N = 16;
        double[] a = structure == DenseMatrixStructure.SymmetricIndefinite ? SymmetricIndefinite(N, 2) : Spd(N, 2);
        using var dA = new DeviceBuffer<double>(a.Length);
        dA.CopyFrom(a);
        using var solver = new DenseDirectSolver<double>(dA, N, structure) { ReleaseWorkspace = true };

        for (int round = 0; round < 3; round++)
        {
            solver.SetMatrix(dA);
            await solver.FactorizeAsync();
            double[] x = [.. Enumerable.Range(0, N).Select(i => i + round * 0.5)];
            using var dB = new DeviceBuffer<double>(N);
            dB.CopyFrom(Multiply(a, x, N, 1));
            await solver.SolveAsync(dB);
            solver.Solve(dB); // a second solve on the solution must also run (A·y = x)
            double[] y = dB.ToArray();
            double[] back = Multiply(a, y, N, 1);
            for (int i = 0; i < N; i++)
            {
                await Assert.That(Math.Abs(back[i] - x[i])).IsLessThan(1e-9);
            }
        }
    }

    // ── SparseDirectSolver: padded right-hand sides, cuDSS 1.x ───────────────

    private static CsrMatrix<double> Tridiagonal(int n, out double[] dense)
    {
        var rowPtr = new List<int> { 0 };
        var cols = new List<int>();
        var vals = new List<double>();
        dense = new double[n * n];
        for (int r = 0; r < n; r++)
        {
            for (int c = Math.Max(0, r - 1); c <= Math.Min(n - 1, r + 1); c++)
            {
                double v = r == c ? 4.0 : -1.0;
                dense[c * n + r] = v;
                cols.Add(c);
                vals.Add(v);
            }

            rowPtr.Add(cols.Count);
        }

        var dRow = new DeviceBuffer<int>(rowPtr.Count);
        var dCol = new DeviceBuffer<int>(cols.Count);
        var dVal = new DeviceBuffer<double>(vals.Count);
        dRow.CopyFrom(rowPtr.ToArray().AsSpan());
        dCol.CopyFrom(cols.ToArray().AsSpan());
        dVal.CopyFrom(vals.ToArray().AsSpan());
        return new CsrMatrix<double>(n, n, dRow, dCol, dVal);
    }

    [Test]
    public async Task SparseDirectSolver_PaddedRightHandSides_LeavePaddingUntouched()
    {
        const int N = 40, Nrhs = 3, Ldb = N + 3, Ldx = N + 7;
        const double Sentinel = -12345.0;
        using var matrix = Tridiagonal(N, out double[] dense);
        double[] x = [.. Enumerable.Range(0, N * Nrhs).Select(i => Math.Sin(i * 0.2))];
        double[] b = Multiply(dense, x, N, Nrhs);

        double[] hB = Enumerable.Repeat(Sentinel, (Ldb * (Nrhs - 1)) + N).ToArray();
        double[] hX = Enumerable.Repeat(Sentinel, (Ldx * (Nrhs - 1)) + N).ToArray();
        for (int j = 0; j < Nrhs; j++)
        {
            Array.Copy(b, j * N, hB, j * Ldb, N);
        }

        using var dB = new DeviceBuffer<double>(hB.Length);
        using var dX = new DeviceBuffer<double>(hX.Length);
        dB.CopyFrom(hB);
        dX.CopyFrom(hX);

        using var solver = new SparseDirectSolver<double>(matrix);
        await solver.SolveAsync(dB, dX, Nrhs, Ldb, Ldx);
        double[] got = dX.ToArray();
        for (int j = 0; j < Nrhs; j++)
        {
            for (int i = 0; i < Ldx && (j * Ldx) + i < got.Length; i++)
            {
                double v = got[(j * Ldx) + i];
                if (i < N)
                {
                    await Assert.That(Math.Abs(v - x[(j * N) + i])).IsLessThan(1e-10);
                }
                else
                {
                    await Assert.That(v).IsEqualTo(Sentinel);
                }
            }
        }

        // B is not modified, padding included.
        await Assert.That(dB.ToArray().SequenceEqual(hB)).IsTrue();
    }

    [Test]
    public async Task SparseDirectSolver_PaddedRightHandSides_ValidatesSizes()
    {
        const int N = 8;
        using var matrix = Tridiagonal(N, out _);
        using var solver = new SparseDirectSolver<double>(matrix);
        using var small = new DeviceBuffer<double>((2 * (N + 1)) + N - 1);
        using var ok = new DeviceBuffer<double>(3 * N);
        await Assert.That(() => solver.Solve(ok, ok, 1, N - 1, N)).Throws<ArgumentOutOfRangeException>();
        await Assert.That(() => solver.Solve(small, ok, 3, N + 1, N)).Throws<ArgumentException>();
        await Assert.That(() => solver.Solve(ok, small, 3, N, N + 1)).Throws<ArgumentException>();
    }

    [Test]
    public async Task CuDss_LoadsVersionedLibrary()
    {
        using var matrix = Tridiagonal(4, out _);
        using var solver = new SparseDirectSolver<double>(matrix);
        string[] known = ["cudss64_1.dll", "cudss64_0.dll", "libcudss.so.1", "libcudss.so.0"];
        await Assert.That(known).Contains(CuDssNative.LibraryName);
    }
}
