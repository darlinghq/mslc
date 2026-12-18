// EXPECT: error is a pointer, a matrix or an atomic that packed puts at an offset its type cannot have
//
// Apple accepts a matrix at offset 1. Its columns would each be bytes; mslc refuses it rather than emit a matrix
// whose MatrixStride layout spirv-val rejects.
struct __attribute__((packed)) P { char c; float2x2 m; };
kernel void packed_attribute_matrix_member_rejected(device P *b [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    b[i].c = 1;
}
