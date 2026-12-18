// EXPECT: valid
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 8
// A digit in a _Pragma that is not an alignment of pack is nothing to refuse: pack(push) and pack(pop) set no
// alignment, and a pragma mslc does not act on is dropped whatever it holds.
_Pragma("pack(push)")
_Pragma("mark section1")
struct S { char c; float a; };
_Pragma("pack ( pop )")
kernel void pragma_operator_with_digit_in_name(device S *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
