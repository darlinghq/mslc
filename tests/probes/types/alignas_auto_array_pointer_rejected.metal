// EXPECT: error is less than the minimum alignment 8
//
// An auto pointer to an array element is held to a pointer's alignment of 8 (local_decls.cpp, array pointer path).
kernel void alignas_auto_array_pointer_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float arr[4] = {1.0, 2.0, 3.0, 4.0};
    alignas(4) auto p = arr;
    out[i] = p[1];
}
