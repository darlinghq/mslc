// EXPECT: error expected ; after an expression statement, found identifier "l"
//
// The name is gone after its block. Apple: "unknown type name 'L'".
kernel void local_struct_out_of_scope_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    {
        struct L { float a; };
    }
    L l = { 1.0 };
    out[i] = l.a;
}
