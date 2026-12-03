// EXPECT: valid
// A non-const member function on a returned value works on a temporary copy; Apple accepts it (#471).
struct Acc { float sum; void add(float v) { sum += v; } float get() const { return sum; } };
Acc make() { Acc a = {1.0f}; return a; }
kernel void k(device float* out [[buffer(0)]])
{
	make().add(1.0f);
	out[0] = make().get();
}
