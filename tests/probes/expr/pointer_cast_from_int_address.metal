// EXPECT: valid
// DISASM: OpSConvert %long
// DISASM: OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint
//
// A signed 32-bit integer read as an address is sign-extended to 64 bits first, as C++ converts it.
struct Params {
    int address;
};

kernel void pointer_cast_from_int_address(constant Params& p [[buffer(0)]], uint tid [[thread_position_in_grid]])
{
    device uint* out = (device uint*)p.address;
    out[tid] = tid;
}
