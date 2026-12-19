// EXPECT: valid
//
// A typedef that declares an enum and names an array of it. Apple: accepted, sizeof(EA) 8.
typedef enum E { X, Y = 5 } EA[2];
static_assert(sizeof(EA) == 8, "size");
kernel void typedef_array_of_enum(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    EA e = { X, Y };
    E one = e[1];
    out[i] = one;
}
