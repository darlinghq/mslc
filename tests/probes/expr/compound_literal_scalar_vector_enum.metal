// EXPECT: valid
// DISASM-MATCH: OpCompositeConstruct %v3float %[0-9]+ %float_0 %float_0
//
// A compound literal of a scalar, a vector and an enum, in arithmetic, a condition and after a cast. Apple: accepted.
enum E { First = 3, Second = 9 };
static_assert(sizeof(enum E) == 4, "an elaborated enum in a type-id");
kernel void compound_literal_scalar_vector_enum(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float3 v = (float3){ 1, 2, 3 } * 2 + (float3){ out[i] };
    float s = -(float){ 2.0 } + (unsigned int){ 3 } + (float)(int){ 4 } + (enum E){ Second };
    if ((bool){ true }) {
        s += v.z;
    }
    out[i] = s;
}
