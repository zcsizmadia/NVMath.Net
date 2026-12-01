// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

using System.Numerics;
using NVMathNet.Interop;

namespace NVMathNet.Tensor;

internal static unsafe class TensorScalars
{
    /// <summary>
    /// Stores <paramref name="value"/> in 16-byte aligned memory inside <paramref name="storage"/>
    /// (at least <see cref="AlignedScalar.StorageSize"/> bytes) using the scalar type that cuTENSOR expects for
    /// <paramref name="computeDesc"/>, and returns the address. Complex tensors take a complex scalar of the compute
    /// precision (<c>cuComplex</c> for 32F, <c>cuDoubleComplex</c> for 64F); the whole slot is zeroed so the imaginary
    /// part and any padding are defined.
    /// </summary>
    public static byte* Store(Span<byte> storage, double value, nint computeDesc) =>
        Store(storage, new Complex(value, 0), computeDesc, complexData: false);

    /// <summary>
    /// Complex version of <see cref="Store(Span{byte}, double, nint)"/>. A non-zero imaginary part is only allowed
    /// for complex tensors (<paramref name="complexData"/>).
    /// </summary>
    public static byte* Store(Span<byte> storage, Complex value, nint computeDesc, bool complexData)
    {
        if (!complexData && value.Imaginary != 0)
        {
            throw new ArgumentException($"A complex scalar {value} needs complex tensors; this operation uses real data.", nameof(value));
        }

        byte* p = AlignedScalar.Store(storage, (byte)0);
        *(ulong*)p = 0;
        *((ulong*)p + 1) = 0;
        if (computeDesc == CuTensorNative.ComputeDesc64F)
        {
            *(double*)p = value.Real;
            *((double*)p + 1) = value.Imaginary;
        }
        else if (computeDesc == CuTensorNative.ComputeDesc16F)
        {
            *(Half*)p = (Half)value.Real;
        }
        else
        {
            *(float*)p = (float)value.Real;
            *((float*)p + 1) = (float)value.Imaginary;
        }

        return p;
    }

    /// <summary>Whether <paramref name="type"/> is a complex CUDA data type (complex64 or complex128).</summary>
    public static bool IsComplex(CudaDataType type) =>
        (TensorDataType)(int)type is TensorDataType.Complex64 or TensorDataType.Complex128;
}
