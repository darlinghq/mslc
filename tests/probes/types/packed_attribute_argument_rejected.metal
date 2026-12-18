// EXPECT: error 'packed' attribute takes no arguments
//
// As Apple: "'packed' attribute takes no arguments".
struct __attribute__((packed(1))) P { char c; float a; };
kernel void packed_attribute_argument_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
