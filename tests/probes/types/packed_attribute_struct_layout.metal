// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 1
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 5
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 3 Offset 21
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 23
// DISASM-MATCH: OpLoad %_arr_uchar_uint_4 %[0-9]+ Aligned 1
// DISASM-MATCH: OpStore %[0-9]+ %[0-9]+ Aligned 1
// DISASM-NOT: OpLoad %uint
// DISASM-NOT: OpLoad %v3int
// DISASM-NOT: Aligned 4
// DISASM-NOT: Aligned 16
// Apple lays a packed struct out with every member at the next byte: sizeof 5 and alignof 1 for { char; float }.
// A member at an offset its type cannot have in SPIR-V is stored as bytes, and is read and written as bytes
// (spirv-val refuses "OpLoad %uint ... Aligned 1": VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314).
struct __attribute__((packed)) P { char c; float a; };
struct __attribute__((packed)) P3 { char c; float3 a; short s; float2x2 m; };
struct __attribute__((packed)) PW { char c; device float *p; bool b; half h; packed_float3 pf; long l; };
struct __attribute__((packed)) PM { char c; float3x3 m; float4 q; };
struct __attribute__((packed)) PE {};
struct __attribute__((packed)) K { uchar c; uint a; int3 v; ushort s; };
static_assert(sizeof(P) == 5 && alignof(P) == 1, "char, float");
static_assert(sizeof(P3) == 35 && alignof(P3) == 1, "float3 keeps its 16 bytes");
static_assert(sizeof(PW) == 32, "pointer, bool, half, packed_float3, long");
static_assert(sizeof(PM) == 65, "matrix");
static_assert(sizeof(PE) == 1, "empty");
static_assert(sizeof(K) == 23 && alignof(K) == 1, "the struct in the buffer");
static_assert(sizeof(P[3]) == 15, "an array steps by the packed size");
kernel void packed_attribute_struct_layout(device const K *in [[buffer(0)]], device K *out [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i].c = in[i].c;
    out[i].a = in[i].a + 2u;
    out[i].v = in[i].v + 3;
    out[i].v[i % 3u] = in[i].v[0];
    out[i].v.y += 1;
    out[i].s = in[i].s;
}
