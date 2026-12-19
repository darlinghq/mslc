// EXPECT: valid
// DISASM-MATCH: OpDecorate %_arr__struct_[0-9]+_uint_2[_0-9]* ArrayStride 16
//
// A typedef that defines a struct and names an array of it; alignas on the struct is the stride. Apple: sizeof(B)
// 32, alignof(B) 16.
typedef struct alignas(16) A { float a; } B[2];
struct Holder { B b; };
static_assert(sizeof(B) == 32, "size");
static_assert(alignof(B) == 16, "align");
kernel void typedef_array_struct_tag(device Holder *h [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    B b = { { 1.0 }, { 2.0 } };
    A one = b[1];
    h[i].b[1].a = one.a;
}
