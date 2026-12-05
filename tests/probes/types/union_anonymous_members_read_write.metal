// EXPECT: valid
// DISASM: OpBitcast %_ptr_PhysicalStorageBuffer_half
// DISASM: OpBitcast %_ptr_PhysicalStorageBuffer_v2half
// RUN: grid=16 local=4 cases=3
// DIFFCHECK-BYTE-LAYOUT: in mslc stores the anonymous union as bytes, Apple reflects typed scalars
// DIFFCHECK-BYTE-LAYOUT: scratch mslc stores the anonymous union as bytes, Apple reflects typed scalars
//
// An anonymous union in a struct (ggml's block_q4_1 has this shape): every alternative starts at the
// union's offset, an anonymous struct is one alternative, and the struct is as big as its largest
// alternative. A member is read and written where it sits in the buffer, so a write through one
// alternative shows through the other.
#include <metal_stdlib>
using namespace metal;

struct Block {
    uchar tag;
    __extension__ union {
        struct { half d; half m; };
        half2 dm;
        uint whole;
    };
    uchar qs[6];
};

kernel void union_anonymous_members_read_write(device const Block* in [[buffer(0)]],
    device Block* scratch [[buffer(1)]], device float* out [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    scratch[i].dm = half2(in[i].m, in[i].d);
    scratch[i].qs[0] = in[i].tag;
    out[i * 8 + 0] = float(in[i].d);
    out[i * 8 + 1] = float(in[i].m);
    out[i * 8 + 2] = float(in[i].dm.x) + float(in[i].dm.y);
    out[i * 8 + 3] = float(in[i].whole & 0xffffu);
    out[i * 8 + 4] = float(scratch[i].d);
    out[i * 8 + 5] = float(scratch[i].m);
    out[i * 8 + 6] = float(scratch[i].qs[0]);
    out[i * 8 + 7] = float(sizeof(Block));
}
