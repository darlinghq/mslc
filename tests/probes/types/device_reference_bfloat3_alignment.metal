// Unpacked device bfloat3& loads and stores keep Aligned 8 (matching vectorLayoutFor(2, 3)).
// EXPECT: valid
// DISASM-MATCH: OpLoad %_arr_ushort_uint_3(_[0-9]+)? %[0-9]+ Aligned 8
// DISASM-MATCH: OpStore %[0-9]+ %[0-9]+ Aligned 8
// DISASM-NO-MATCH: OpLoad %_arr_ushort_uint_3(_[0-9]+)? %[0-9]+ Aligned 2
// DISASM-NO-MATCH: OpStore %[0-9]+ %[0-9]+ Aligned 2
#include <metal_stdlib>
using namespace metal;

static void copy_vec(const device bfloat3& src, device bfloat3& dst) {
    dst = src;
}

kernel void k(device bfloat3* a [[buffer(0)]], device bfloat3* b [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    copy_vec(a[i], b[i]);
}
