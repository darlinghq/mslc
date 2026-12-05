// EXPECT: error does not match any entry-point template
// Apple: "candidate template ignored: could not match" when the specialisation's own signature differs from the typedef's.
#include <metal_stdlib>
using namespace metal;
template <typename T, short F>
kernel void k(device T* out [[buffer(0)]], constant int& n [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
	out[tid] = (T)(n + F);
}
typedef decltype(k<float, 1>) k_t;
template [[host_name("k_half")]] kernel k_t k<half, 2>;
