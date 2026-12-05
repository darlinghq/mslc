// EXPECT: valid
// DISASM-MATCH: OpEntryPoint GLCompute %[0-9]+ "k_f32_1"
// DISASM-MATCH: OpEntryPoint GLCompute %[0-9]+ "k_f32_2"
// REFLECT: "name": "k_f32_2"
// Apple: a typedef of decltype of one specialisation names the signature of every explicit instantiation.
#include <metal_stdlib>
using namespace metal;
template <typename T, short F>
kernel void k(device T* out [[buffer(0)]], constant int& n [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
	out[tid] = (T)(n + F);
}
typedef decltype(k<float, 1>) k_t;
template [[host_name("k_f32_1")]] kernel k_t k<float, 1>;
template [[host_name("k_f32_2")]] kernel k_t k<float, 2>;
