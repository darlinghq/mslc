// EXPECT: error excess elements in array initializer
//
// Apple: "excess elements in array initializer".
struct S { int a[2]; int b; };
constant S g = { { 1, 2, 3 }, 5 };
kernel void constant_struct_array_member_excess_rejected(device S *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = g;
}
