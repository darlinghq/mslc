// EXPECT: error nests structs too deeply
//
// A struct that contains itself, as a field of another. Apple: "field has incomplete type 'A'".
struct A { float f; A x; };
struct B { A a; };
kernel void struct_containing_itself_in_field_rejected(device B *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i].a.f = 1;
}
