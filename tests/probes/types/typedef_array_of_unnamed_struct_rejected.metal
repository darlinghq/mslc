// EXPECT: error a typedef of an array of an unnamed enum or struct is not supported
//
// mslc is stricter than Apple, which accepts it: an unnamed struct takes its typedef's name, and here that name is
// the array's.
typedef struct { float a; int b; } B[2];
kernel void typedef_array_of_unnamed_struct_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    B b = { { 1.0, 2 }, { 3.0, 4 } };
    out[i] = b[0].b;
}
