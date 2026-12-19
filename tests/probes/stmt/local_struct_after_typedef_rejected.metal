// EXPECT: error redefinition of "S": declared as typedef and again as struct
//
// The same input at file scope is refused with the same text; a block must not let the struct
// silently replace the typedef.
kernel void local_struct_after_typedef_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    typedef float S;
    struct S { int a; };
    S x = {1};
    out[i] = (float)x.a;
}
