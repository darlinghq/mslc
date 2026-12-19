// EXPECT: valid
//
// Post-merge regression probe for local struct declarator forms and enclosing member-state isolation:
// parenthesized declarator, deduced array length, deferred sizeof(expr) array length, and a local struct
// with a member function inside an enclosing struct's member function that calls a static member afterwards.
struct Outer {
    int base;
    static int bonus() { return 7; }
    int compute() const {
        struct Inner {
            int a;
            int get() const { return a + 1; }
        } i = { base };
        return i.get() + bonus();
    }
};

kernel void local_struct_declarator_forms(device int *out [[buffer(0)]], uint idx [[thread_position_in_grid]])
{
    int x = 1;
    struct L1 { int a; } (l1) = { 2 };
    struct L2 { int a; } l2[] = {{ 3 }, { 4 }};
    struct L3 { int a; } l3[sizeof(x)];
    l3[0].a = 5;
    Outer o = { 6 };
    out[idx] = l1.a + l2[1].a + l3[0].a + o.compute();
}
