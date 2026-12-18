// EXPECT: error packed is lowered on the definition of a struct and on a field, after its name; here it is not
//
// Apple accepts packed on an enum (sizeof 1). mslc has one size for an enum and says so.
enum __attribute__((packed)) E { first, second };
kernel void packed_attribute_enum_rejected(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i] = sizeof(E);
}
