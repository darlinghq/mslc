// EXPECT: valid
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 8
// pack(), pack(push) and pack(pop) set no alignment, so the struct keeps Apple's unpacked layout (sizeof 8).
#pragma pack(push)
#pragma pack()
struct S { char c; float a; };
#pragma pack(pop)
static_assert(sizeof(S) == 8, "unpacked");
kernel void pragma_pack_without_alignment(device S *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
