// EXPECT: valid
//
// A block's struct names the block's typedef, and has member types and enumerators of its own. Apple: accepted.
kernel void local_struct_member_types(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    typedef float F;
    struct L { typedef int I; enum { N = 3 }; F a; I b; float c[N]; };
    L l = { 1.0, 2, { 3, 4, 5 } };
    L::I n = 6;
    out[i] = l.a + l.b + l.c[2] + n + L::N;
}
