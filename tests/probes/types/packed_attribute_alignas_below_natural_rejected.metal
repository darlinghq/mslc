// EXPECT: error alignas(2) on the member "a" is less than its natural alignment, 4
//
// packed does not lower what alignas may ask of a member: Apple refuses this too ("requested alignment is less than
// minimum alignment of 4 for type 'float'"). __attribute__((aligned(2))) is the spelling that works.
struct __attribute__((packed)) P { char c; alignas(2) float a; };
kernel void packed_attribute_alignas_below_natural_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
