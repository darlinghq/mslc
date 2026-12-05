// EXPECT: valid
// The union starts at byte 4 of Block (after the uchar, padded to the union's alignment) and is 8 bytes, so
// tail is at 12. Each member is read through a pointer of its own type, which is unique per member here, at the
// byte offset it has in the union: a at 0, b at 2 and c at 4 (an anonymous struct's members), dm and w at 0
// (their own alternatives). The needle for each is the access chain's last index followed directly by the bitcast
// to the member's type; the offset constant is anchored so that %uint_2 does not match %uint_20 or %uint_2_0.
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 4
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 12
// DISASM-MATCH: OpAccessChain %_ptr_PhysicalStorageBuffer_uchar [^ ]+ [^ ]+ [^ ]+ [^ ]+ %uint_0(_[0-9]+)?[^0-9_%]+%[0-9]+ = OpBitcast %_ptr_PhysicalStorageBuffer_half
// DISASM-MATCH: OpAccessChain %_ptr_PhysicalStorageBuffer_uchar [^ ]+ [^ ]+ [^ ]+ [^ ]+ %uint_2(_[0-9]+)?[^0-9_%]+%[0-9]+ = OpBitcast %_ptr_PhysicalStorageBuffer_ushort
// DISASM-MATCH: OpAccessChain %_ptr_PhysicalStorageBuffer_uchar [^ ]+ [^ ]+ [^ ]+ [^ ]+ %uint_4(_[0-9]+)?[^0-9_%]+%[0-9]+ = OpBitcast %_ptr_PhysicalStorageBuffer_float
// DISASM-MATCH: OpAccessChain %_ptr_PhysicalStorageBuffer_uchar [^ ]+ [^ ]+ [^ ]+ [^ ]+ %uint_0(_[0-9]+)?[^0-9_%]+%[0-9]+ = OpBitcast %_ptr_PhysicalStorageBuffer_v2half
// DISASM-MATCH: OpAccessChain %_ptr_PhysicalStorageBuffer_uchar [^ ]+ [^ ]+ [^ ]+ [^ ]+ %uint_0(_[0-9]+)?[^0-9_%]+%[0-9]+ = OpBitcast %_ptr_PhysicalStorageBuffer_uint
#include <metal_stdlib>
using namespace metal;

struct Block {
    uchar tag;
    union {
        struct { half a; ushort b; float c; };
        half2 dm;
        uint w;
    };
    uchar tail;
};

kernel void union_anonymous_member_byte_offset(device const Block* in [[buffer(0)]], device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = float(in[i].a) + float(in[i].b) + in[i].c + float(in[i].dm.x) + float(in[i].w) + float(in[i].tail);
}
