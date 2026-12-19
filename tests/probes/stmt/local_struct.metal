// EXPECT: valid
// DISASM-MATCH: OpTypePointer Function %_struct_[0-9]+
//
// A struct defined in a block, with declarators after its brace, without a name, as an array element, copied and
// assigned, and named again with the struct keyword. Apple: accepted, sizeof(L) 8, sizeof(W) 32.
kernel void local_struct(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct L { float a; int b; };
    struct W { float a; float3 v; } w = { 1.0, float3(2) }, x;
    struct { float a; } anonymous = { 3.0 };
    static_assert(sizeof(L) == 8 && sizeof(W) == 32 && sizeof(w) == 32, "size");
    L l = { 1.0, 2 };
    struct L again = l;
    L ls[2] = { { 4.0, 5 }, { 6.0, 7 } };
    x = w;
    x.v.y = 8;
    out[i] = l.a + again.b + ls[1].a + x.v.y + anonymous.a + L{ 9.0, 10 }.b + (struct L){ 11.0 }.a;
}
