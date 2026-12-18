// EXPECT: valid
// DISASM-MATCH: OpDecorate %_arr__arr_uchar_uint_4_uint_3[_0-9]* ArrayStride 4
// DISASM-MATCH: OpDecorate %_arr__struct_[0-9]+_uint_2[_0-9]* ArrayStride 5
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 13
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 23
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 6
// DISASM-NOT: OpLoad %float
// DISASM-NOT: OpLoad %uint
// An array member of a packed struct starts at any byte and still steps by its element; an anonymous union in a
// packed struct starts at the next byte, and its members are read as bytes there. Sizes are Apple's.
struct __attribute__((packed)) P { char c; float a; };
struct __attribute__((packed)) PArr { char c; float a[3]; P p[2]; };
struct __attribute__((packed)) PU { char c; union { float f; uint u; char b; }; char d; };
struct __attribute__((packed)) PS { char c; array<float, 2> a; };
static_assert(sizeof(PArr) == 23, "arrays");
static_assert(sizeof(PU) == 6 && alignof(PU) == 1, "union");
static_assert(sizeof(PS) == 9, "array<T, N>");
kernel void packed_attribute_arrays_and_union(device PArr *a [[buffer(0)]], device PU *u [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    a[i].a[i % 3u] = a[i].p[1].a;
    u[i].u += uint(u[i].f);
}
