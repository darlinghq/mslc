// EXPECT: error use of "F" with tag type that does not match previous declaration
//
// "typedef struct F B;" matches Apple: "use of 'F' with tag type that does not match previous declaration".
enum F { First };
typedef struct F B;
kernel void typedef_struct_of_enum_name_rejected(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    out[i] = 1.0f;
}
