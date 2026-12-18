// EXPECT: valid
// DISASM-NOT: _arr_uchar
// DISASM: OpTypeStruct %char %float %v3float
// In thread and threadgroup memory a packed struct is a plain SPIR-V struct: logical memory has no layout, and
// mslc lowers no pointer cast into it. sizeof and alignof are still Apple's (sizeof(tg) is 2 * 21).
struct __attribute__((packed)) P { char c; float a; float3 v; };
kernel void packed_attribute_thread_memory(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    P l;
    threadgroup P tg[2];
    static_assert(sizeof(tg) == 42 && sizeof(l) == 21 && alignof(l) == 1 && alignof(l.v) == 1, "Apple's sizes");
    l.c = 1;
    l.a = float(i);
    l.v = float3(1, 2, 3);
    tg[i & 1u] = l;
    tg[i & 1u].v.y += l.a;
    out[i] = tg[i & 1u].v.y + float(sizeof(tg));
}
