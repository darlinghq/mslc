// EXPECT: error an unnamed struct in a block declares nothing
//
// Apple: "anonymous structs and classes must be class members".
kernel void local_struct_unnamed_without_declarator_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct { int a; };
    out[i] = 1;
}
