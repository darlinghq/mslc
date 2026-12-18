// EXPECT: error #pragma pack with an alignment is not supported
//
// Apple lays the structs after "#pragma pack(push, 1)" out packed (sizeof 5 here). mslc has no pack state, and
// dropping the pragma would give 8, so it is refused; __attribute__((packed)) is the spelling that is lowered.
#pragma pack(push, 1)
struct S { char c; float a; };
#pragma pack(pop)
kernel void pragma_pack_rejected(device S *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
