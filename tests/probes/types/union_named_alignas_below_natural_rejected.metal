// EXPECT: error alignas(2) on the struct "U" is less than its natural alignment, 4
//
// Apple: "requested alignment is less than minimum alignment of 4 for type 'U'".
union alignas(2) U { float a; int b; };
kernel void union_named_alignas_below_natural_rejected(device U *u [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    u[i].a = 1.0;
}
