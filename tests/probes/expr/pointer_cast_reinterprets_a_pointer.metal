// EXPECT: valid
// DISASM-MATCH: OpBitcast %_ptr_PhysicalStorageBuffer_uint %
// DISASM-MATCH: OpBitcast %_ptr_PhysicalStorageBuffer_v4half %
// DISASM-NOT: OpBitcast %_ptr_PhysicalStorageBuffer_float %
//
// A char buffer read as uint and half4 through C-style pointer casts, as a byte-addressed
// container does: the address is kept and the pointee type changes. diffcheck
// pointer_cast_forms.metal compares the values with Apple's.
inline uint read_word(const device char* buf, uint at)
{
    return *(device const uint*)(buf + at);
}

kernel void pointer_cast_reinterprets_a_pointer(device const char* raw [[buffer(0)]], device uint* out [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    half4 h = *((device const half4*)(raw + 16 + i * 8));
    out[i] = read_word(raw, i * 4) + as_type<uint2>(h).x;
}
