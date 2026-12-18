// EXPECT: error #pragma pack with an alignment is not supported
//
// The _Pragma spelling of pack(1) is refused as the directive is.
_Pragma("pack(1)")
struct S { char c; float a; };
kernel void pragma_pack_operator_rejected(device S *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
