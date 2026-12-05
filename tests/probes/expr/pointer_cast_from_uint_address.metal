// EXPECT: valid
// DISASM: OpUConvert %ulong
// DISASM-NOT: OpSConvert
// DISASM: OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint
//
// A 32-bit unsigned integer read as an address is zero-extended to 64 bits first.
struct Params {
    uint address;
};

kernel void pointer_cast_from_uint_address(constant Params& p [[buffer(0)]], uint tid [[thread_position_in_grid]])
{
    device uint* out = (device uint*)p.address;
    out[tid] = tid;
}
