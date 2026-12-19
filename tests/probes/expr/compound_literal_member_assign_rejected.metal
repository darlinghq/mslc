// EXPECT: error not assignable
//
// A compound literal is a temporary. Apple: "expression is not assignable".
struct F { float a; int b; };
kernel void compound_literal_member_assign_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    (F){ 1.0, 2 }.a = 3;
    out[i] = 1;
}
