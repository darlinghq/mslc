// EXPECT: error packed is lowered on the definition of a struct and on a field, after its name; here it is not
//
// Apple ignores packed on a typedef of an existing struct, with a warning. mslc refuses packed there.
struct P { char c; float a; };
typedef P __attribute__((packed)) PT;
kernel void packed_attribute_typedef_of_type_rejected(device PT *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
