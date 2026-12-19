// EXPECT: error "x" is not a parameter, local, constant or builtin
//
// A member function of a block's struct cannot read the enclosing function's locals. Apple: "reference to local
// variable 'x' declared in enclosing function".
kernel void local_struct_enclosing_local_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float x = 1;
    struct L { float get() { return x; } };
    L l;
    out[i] = l.get();
}
