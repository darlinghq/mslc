// EXPECT: valid
// DISASM-MATCH: OpFunctionCall %float %[0-9]+ %[0-9]+
//
// A block's struct with a member function, a static one and a constructor, which call a helper declared above the
// enclosing function; also inside a member function and a class template's, which still
// name their own members and class after it. Apple: accepted.
static float twice(float x) { return x * 2; }
struct S {
    float a;
    float base() const { return a; }
    float get() const { struct M { float v; float doubled() const { return twice(v); } }; M m = { a }; return m.doubled() + a + base(); }
};
template <typename T> struct Box {
    T v;
    T get() const { struct I { T a; }; I inner = { v }; Box copy = { inner.a }; return copy.v; }
};
kernel void local_struct_member_functions(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct L {
        float a;
        L(float x) : a(x) {}
        float get() const { return twice(a); }
        float both() const { return get() + a; }
        static float two() { return 2; }
    };
    L l(1.0);
    S s = { 3.0 };
    Box<float> b = { 4.0 };
    Box<int> c = { 5 };
    out[i] = l.both() + L::two() + s.get() + b.get() + c.get();
}
