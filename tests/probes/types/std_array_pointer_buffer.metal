// EXPECT: valid
// Device and constant pointers to array<T, N> as entry-point buffer parameters: (*p)[i], p[j][i],
// struct elements, pointer arithmetic, size/front/back, and runtime-sized array<T, 1> indexing past 1.
// DISASM: OpTypeRuntimeArray %uint
// DISASM: OpIMul
#include <metal_stdlib>
using namespace metal;
struct Item { float4 v; uint tag; };
kernel void k(
    device array<float, 4>* out [[buffer(0)]],
    const device array<uint, 1>* data [[buffer(1)]],
    constant array<float2, 2>* cbuf [[buffer(2)]],
    const device array<Item, 1>* items [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    uint base = i * 4u;
    float a = as_type<float>((*data)[base]);
    float b = as_type<float>((*data)[base + 3u]);
    float c = (*cbuf)[0].x + cbuf->back().y + float(cbuf->size()) + float((*cbuf).size());
    float d = (*items)[i].v.x + float((*items)[i].tag);
    out[i][0] = a;
    out[i][1] = b;
    out[i][2] = c;
    out[i][3] = d + as_type<float>((*(data + 1))[i]);
}
