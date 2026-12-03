// EXPECT: error returns a reference
// Apple accepts (a += b) += c and changes a twice; mslc's reference-returning call returns a copy, so the second
// += would change the copy. It is refused rather than run on it (known-issues.md, struct operators).
struct A { float x; thread A& operator+=(A o) { x += o.x; return *this; } };
kernel void k(device float* r [[buffer(0)]])
{
	A a{1.0}; A b{2.0}; A c{3.0};
	(a += b) += c;
	r[0] = a.x;
}
