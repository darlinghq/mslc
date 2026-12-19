// EXPECT: error variable has incomplete type "F"
//
// "struct F;" in a block is a new incomplete type, not the file's F. Apple: "variable has incomplete type 'F'".
struct F { float a; };
kernel void local_struct_forward_incomplete_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct F;
    F f = { 1.0 };
    out[i] = f.a;
}
