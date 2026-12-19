// EXPECT: error with tag type that does not match previous declaration
//
// "union S" names a struct. Apple: "use of 'S' with tag type that does not match previous declaration".
struct S { float a; };
kernel void union_named_tag_mismatch_rejected(device union S *s [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    s[i].a = 1.0;
}
