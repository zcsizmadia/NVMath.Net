// Copyright (c) 2026 Zoltan Csizmadia. All rights reserved.
// Licensed under the MIT License.

namespace NVMathNet.Interop;

// Device attribute query. Signature and attribute values verified against cuda_runtime_api.h / driver_types.h (CUDA 13.2).
public static unsafe partial class CudaRuntime
{
    /// <summary><c>cudaDevAttrComputeCapabilityMajor</c>.</summary>
    public const int DevAttrComputeCapabilityMajor = 75;

    /// <summary><c>cudaDevAttrComputeCapabilityMinor</c>.</summary>
    public const int DevAttrComputeCapabilityMinor = 76;

    /// <summary>Returns a device attribute (<c>cudaDeviceGetAttribute</c>).</summary>
    public static int DeviceGetAttribute(int attribute, int device)
    {
        int value;
        CheckError(((delegate* unmanaged[Cdecl]<int*, int, int, CudaError>)
            NativeLibraryLoader.GetExport(LibName, "cudaDeviceGetAttribute"))(&value, attribute, device));
        return value;
    }
}
