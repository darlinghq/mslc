// EXPECT: error &b[i].m is not lowered yet
//
// Apple accepts the address of a packed member with -Waddress-of-packed-member. A device uint* to it would be
// read with the alignment of a uint, which the member does not have, so the address must not leave the access.
struct __attribute__((packed)) P { uchar c; uint a; };
static uint read(device uint *p) { return *p; }
kernel void packed_attribute_address_of_member_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].c = uchar(read(&b[i].a));
}
