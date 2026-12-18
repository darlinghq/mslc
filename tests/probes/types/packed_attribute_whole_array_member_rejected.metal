// EXPECT: error is one packed leaves unaligned, and is lowered element by element only
//
// An array<T, N> member at an unaligned offset is read and written element by element; the whole array as one
// value is not lowered there. Apple accepts it.
struct __attribute__((packed)) P { uchar c; array<uint, 2> a; };
kernel void packed_attribute_whole_array_member_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    array<uint, 2> x = b[i].a;
    b[i].a[0] = x[1];
}
