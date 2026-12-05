// EXPECT: valid
// DISASM: OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uchar
// DISASM: OpConvertUToPtr %_ptr_PhysicalStorageBuffer_uint
//
// A 64-bit address held in a constant struct, read as a pointer: the integer is the address.
struct Params {
    ulong in;
    ulong out;
};

kernel void pointer_cast_from_integer_address(constant Params& p [[buffer(0)]], uint tid [[thread_position_in_grid]])
{
    device const uint8_t* in = (device const uint8_t*)p.in;
    device uint* out = (device uint*)p.out;
    out[tid] = in[tid];
}
