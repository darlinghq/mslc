// EXPECT: error packed on the declaration of "Fwd" without a body
//
// Apple accepts packed on a forward declaration and the plain definition inherits it (sizeof 5). mslc keeps no
// attribute for a tag that has no body yet, so it refuses the declaration rather than lay the struct out unpacked.
struct __attribute__((packed)) Fwd;
struct Fwd { char c; float a; };
kernel void packed_attribute_forward_declaration_rejected(device Fwd *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].a = 1;
}
