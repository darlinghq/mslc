// EXPECT: error #pragma pack with an alignment is not supported
//
// _Pragma with a macro for the alignment, which Apple honours too (sizeof 5).
#define AL 1
_Pragma("pack(AL)")
struct S { char c; float a; };
kernel void pragma_pack_operator_macro_alignment_rejected(device S *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
