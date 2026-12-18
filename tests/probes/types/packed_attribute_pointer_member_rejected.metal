// EXPECT: error is a pointer, a matrix or an atomic that packed puts at an offset its type cannot have
//
// Apple accepts a pointer member at offset 1. mslc does not put a buffer address together from bytes.
struct __attribute__((packed)) P { char c; device float *p; };
kernel void packed_attribute_pointer_member_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].c = 1;
}
