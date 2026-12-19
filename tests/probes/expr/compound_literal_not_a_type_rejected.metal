// EXPECT: error expected a type in the parentheses before a braced list
//
// Parentheses followed by a brace hold a type. Apple: "expected ';' after expression".
kernel void compound_literal_not_a_type_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float x = 1;
    out[i] = (x){ 1.0 };
}
