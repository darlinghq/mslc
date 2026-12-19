// EXPECT: valid
//
// "struct F;" in a block declares a new type of the block, which a definition after it completes; it hides the
// file's F to the end of the block only. Apple: accepted, sizeof(F) 8 in the block.
struct F { float a; };
kernel void local_struct_forward(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    F file = { 1.0 };
    {
        struct F;
        struct F;
        struct F { int x; int y; };
        struct F;
        static_assert(sizeof(F) == 8, "the block's");
        F f = { 1, 2 };
        out[i] = f.y;
    }
    {
        struct F;
    }
    F again = { 2.0 };
    out[i] += file.a + again.a;
}
