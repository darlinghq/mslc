// EXPECT: valid
//
// Two structs with constructors and static members in one block: the second's are declared where the enclosing
// function is too, whatever the first one's members took. Apple: accepted.
kernel void local_struct_two_with_members(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    struct A { float a; A(float v) : a(v) {} static float one() { return 1; } };
    struct B { float b; B(float v) : b(v) {} static float two() { return 2; } };
    A x(3);
    B y(4);
    out[i] = x.a + y.b + A::one() + B::two();
}
