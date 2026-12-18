// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 1
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 8
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 8
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 16
// DISASM-MATCH: OpLoad %float %[0-9]+ Aligned 4
// packed with an alignment: the struct's own aligned or alignas pads its size and leaves the members packed; a
// field's own alignas or aligned survives packed, and that field keeps its type. Sizes are Apple's.
struct __attribute__((packed, aligned(8))) PA { char c; float a; };
struct __attribute__((packed)) alignas(4) PA4 { char c; float a; };
struct __attribute__((packed)) alignas(2) PA2 { float a; };
struct __attribute__((packed)) PF { char c; alignas(8) float a; char d; };
struct __attribute__((packed)) PG { char c; float a __attribute__((aligned(2))); char d; };
struct I16 { alignas(16) int x; };
struct __attribute__((packed)) PI { char c; I16 i; };
static_assert(sizeof(PA) == 8 && alignof(PA) == 8, "packed, aligned(8)");
static_assert(sizeof(PA4) == 8 && alignof(PA4) == 4, "packed alignas(4)");
static_assert(sizeof(PA2) == 4 && alignof(PA2) == 2, "alignas(2) is not below a packed float");
static_assert(sizeof(PF) == 16 && alignof(PF) == 8, "field alignas");
static_assert(sizeof(PG) == 8 && alignof(PG) == 2, "field aligned(2)");
static_assert(sizeof(PI) == 17 && alignof(PI) == 1, "a member type's alignas is dropped");
kernel void packed_attribute_with_aligned(device float *out [[buffer(0)]], device PA *a [[buffer(1)]],
    device PF *f [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    out[i] = a[i].a + f[i].a;
}
