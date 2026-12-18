// EXPECT: error #pragma pack with an alignment is not supported
//
// The alignment may be a macro: Apple expands it and packs the struct (sizeof 5). It is refused like a literal.
#define AL 1
#pragma pack(push, AL)
struct S { char c; float a; };
#pragma pack(pop)
kernel void pragma_pack_macro_alignment_rejected(device S *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
