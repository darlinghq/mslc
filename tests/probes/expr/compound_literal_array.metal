// EXPECT: valid
// DISASM-MATCH: OpCompositeConstruct %_arr_float_uint_4 %float_1 %float_2 %float_3 %float_4
//
// A compound literal of an array is a value that is indexed where it is written. Apple: accepted.
typedef float V[2];
struct F { float a; };
kernel void compound_literal_array(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = (float[4]){ 1.0, 2.0, 3.0, 4.0 }[i & 3] + (V){ 5.0, 6.0 }[1]
        + (float[2][2]){ { 1.0, 2.0 }, { 3.0, out[i] } }[i & 1][1] + (F[2]){ { 7.0 }, { 8.0 } }[i & 1].a;
}
