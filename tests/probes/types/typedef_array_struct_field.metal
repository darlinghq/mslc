// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 16
// DISASM-MATCH: OpDecorate %_arr__arr_v3float_uint_2[_0-9]*_uint_2[_0-9]* ArrayStride 32
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 80
//
// A field whose type is an array typedef, alone, with a length of its own, and after alignas. Apple: sizeof(S) 96,
// sizeof(T) 28, sizeof(A) 32.
typedef float3 V[2];
typedef float F[2];
struct S { int n; V v[2]; int m; };
struct T { F a, b[2]; float c; };
struct A { float f; alignas(16) F v; };
static_assert(sizeof(S) == 96, "array of the typedef");
static_assert(sizeof(T) == 28, "two declarators");
static_assert(sizeof(A) == 32, "alignas on the field");
kernel void typedef_array_struct_field(device S *s [[buffer(0)]], device T *t [[buffer(1)]], device A *a [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    s[i].v[1][1] = float3(t[i].b[1][1] + a[i].v[1]);
}
