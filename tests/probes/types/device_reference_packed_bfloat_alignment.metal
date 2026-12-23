// MSL 2.5: a device packed_bfloat3& helper parameter loads and stores with Aligned 2, not Aligned 4 or Aligned 8.
// EXPECT: valid
// DISASM-MATCH: OpLoad %_arr_ushort_uint_3(_[0-9]+)? %[0-9]+ Aligned 2
// DISASM-MATCH: OpStore %[0-9]+ %[0-9]+ Aligned 2
// DISASM-NO-MATCH: OpLoad %_arr_ushort_uint_3(_[0-9]+)? %[0-9]+ Aligned 4
// DISASM-NO-MATCH: OpLoad %_arr_ushort_uint_3(_[0-9]+)? %[0-9]+ Aligned 8
// DISASM-NO-MATCH: OpStore %[0-9]+ %[0-9]+ Aligned 4
// DISASM-NO-MATCH: OpStore %[0-9]+ %[0-9]+ Aligned 8
#include <metal_stdlib>
using namespace metal;

static void copy_packed(const device packed_bfloat3& src, device packed_bfloat3& dst) {
    dst = src;
}

kernel void k(device packed_bfloat3* a [[buffer(0)]], device packed_bfloat3* b [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    copy_packed(a[i], b[i]);
}
