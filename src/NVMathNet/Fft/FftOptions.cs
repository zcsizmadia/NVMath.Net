// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

namespace NVMathNet.Fft;

/// <summary>Direction of the FFT transform.</summary>
public enum FftDirection
{
    /// <summary>Forward FFT (DFT).</summary>
    Forward = -1,
    /// <summary>Inverse FFT (IDFT).</summary>
    Inverse = 1,
}

/// <summary>The type of FFT transform.</summary>
public enum FftType
{
    /// <summary>Complex-to-complex FFT.</summary>
    C2C,
    /// <summary>Real-to-complex (forward half-spectrum) FFT.</summary>
    R2C,
    /// <summary>Complex-to-real (inverse half-spectrum) FFT.</summary>
    C2R,
}

/// <summary>
/// Options controlling the behaviour of an <see cref="Fft"/> operation.
/// </summary>
public sealed class FftOptions
{
    /// <summary>
    /// The type of FFT to perform.
    /// <c>null</c> means auto-detect from the input element type:
    /// <see cref="FftType.C2C"/> for complex input, <see cref="FftType.R2C"/> for real input.
    /// </summary>
    public FftType? FftType { get; set; }

    /// <summary>
    /// If <c>true</c>, the result overwrites the input buffer. Supported for <see cref="FftType.C2C"/> only: in-place
    /// real transforms need a padded real layout, so R2C/C2R with this option throw <see cref="NotSupportedException"/>.
    /// Default: <c>false</c>.
    /// </summary>
    public bool InPlace { get; set; }

    /// <summary>
    /// Reserved; currently not used by the library (the logical size of a C2R transform is given by the output shape).
    /// For C2R FFTs: whether the logical last-axis size is even or odd.
    /// Default: <see cref="LastAxisParity.Even"/>.
    /// </summary>
    public LastAxisParity LastAxisParity { get; set; } = LastAxisParity.Even;

    /// <summary>
    /// Reserved; currently not used by the library (operands must already be on the device).
    /// CUDA device to use when input resides on the host.
    /// Default: device 0.
    /// </summary>
    public int DeviceId { get; set; }

    /// <summary>
    /// When <c>true</c>, execute calls block until the GPU operation is complete.
    /// When <c>false</c> (default), execute launches the kernel and returns immediately.
    /// Use <see cref="Fft.SynchronizeAsync"/> to wait for completion.
    /// </summary>
    public bool Blocking { get; set; }

    /// <summary>
    /// Scaling applied to the output after each transform. cuFFT itself never scales, so
    /// <see cref="FftNormalization.None"/> (the default) leaves a forward+inverse round trip
    /// multiplied by the signal size N.
    /// </summary>
    public FftNormalization Normalization { get; set; } = FftNormalization.None;

    /// <summary>
    /// Device callback that cuFFT calls to load each input element (nvmath-python <c>prolog</c>); <c>null</c> (default)
    /// reads the input directly. See <see cref="FftCallback"/>. Plans with callbacks are not cached by
    /// <see cref="FftPlanCache"/>.
    /// </summary>
    public FftCallback? Prolog { get; set; }

    /// <summary>
    /// Device callback that cuFFT calls to store each output element (nvmath-python <c>epilog</c>); <c>null</c>
    /// (default) writes the output directly. See <see cref="FftCallback"/>.
    /// </summary>
    public FftCallback? Epilog { get; set; }

    /// <summary>A shallow copy, so callers' options objects are never mutated or read lazily.</summary>
    internal FftOptions Clone() => (FftOptions)MemberwiseClone();
}

/// <summary>Output scaling modes, named after NumPy's <c>norm</c> argument.</summary>
public enum FftNormalization
{
    /// <summary>No scaling (cuFFT behaviour).</summary>
    None,
    /// <summary>Scale by <c>1/N</c> on inverse transforms only (NumPy <c>"backward"</c>).</summary>
    Backward,
    /// <summary>Scale by <c>1/N</c> on forward transforms only (NumPy <c>"forward"</c>).</summary>
    Forward,
    /// <summary>Scale by <c>1/√N</c> on every transform, making it unitary (NumPy <c>"ortho"</c>).</summary>
    Orthonormal,
}

/// <summary>For C2R FFTs, specifies whether the reconstructed last-axis size is even or odd.</summary>
public enum LastAxisParity
{
    /// <summary>Last axis size = 2*(m-1) where m is the last input axis size.</summary>
    Even,
    /// <summary>Last axis size = 2*m-1 where m is the last input axis size.</summary>
    Odd,
}

/// <summary>
/// Strongly-typed element types supported by the FFT.
/// </summary>
internal enum FftElementType
{
    Float32,   // float  — R2C/C2R/C2C single
    Float64,   // double — D2Z/Z2D/Z2Z double
    Complex64,  // (float,  float) — C2C / C2R input / R2C output
    Complex128, // (double, double) — Z2Z / Z2D input / D2Z output
}
