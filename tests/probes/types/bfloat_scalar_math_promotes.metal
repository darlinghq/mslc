// EXPECT: valid
// Apple (black-box, macOS 27.3): a scalar bfloat converts to float for the math and common functions, and the
// result is a float, so it needs a cast to go back. A half or an integer beside it converts to float too.
#include <metal_stdlib>
using namespace metal;
template<typename T> struct IsFloat { static constant int value = 0; };
template<> struct IsFloat<float> { static constant int value = 1; };
template<typename T> static void take(T x, device float* o) { o[0] += float(IsFloat<T>::value) + float(x); }
kernel void k(device float* o [[buffer(0)]], device bfloat* a [[buffer(1)]], device half* h [[buffer(2)]]) {
	bfloat x = a[0];
	bfloat y = a[1];
	take(log(x), o);
	o[1] = fma(x, h[0], y) + pow(x, 2) + pow(x, h[0]) + nextafter(x, y) + fract(x) + fmax(x, y);
	o[2] = max(x, 1.5f) + clamp(x, y, 1.0f) + min(o[0], x) + max3(x, y, 1.0f) + median3(x, 0.0f, 1.0f);
	o[3] = precise::sqrt(x) + fast::exp(x) + float(ilogb(x)) + ldexp(x, 2);
	int e;
	float c;
	o[4] = frexp(x, e) + sincos(x, c) + c + float(e);
	a[2] = bfloat(exp(x));
}
