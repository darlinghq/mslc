// EXPECT: error narrow
//
// The list is a braced initialiser, so a narrowing conversion is refused. Apple: "type 'float' cannot be narrowed
// to 'int' in initializer list".
kernel void compound_literal_narrowing_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = (int){ out[i] };
}
