// EXPECT: valid
// DISASM: %ulong_4 = OpConstant %ulong 4
//
// A block's "union U;" is a new tag, so it does not have to match the file's "struct U". Apple: accepted, 4.
struct U { int a; int b; };
kernel void local_union_hides_file_struct(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    union U;
    union U { float a; int b; };
    out[i] = sizeof(U);
}
