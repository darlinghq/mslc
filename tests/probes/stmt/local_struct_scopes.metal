// EXPECT: valid
//
// A block's struct leaves scope with the block: two functions and two blocks reuse a name, and one hides a
// file-scope struct only inside its block. Apple: accepted, with these sizes.
struct L { int x; int y; int z; };
static float first(float x) { struct T { float a; float b; }; T t = { x, 2 }; return t.a + t.b; }
static float second(int x) { struct T { int a; }; T t = { x }; return t.a; }
kernel void local_struct_scopes(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    L outer = { 1, 2, 3 };
    float sum = first(1) + second(2);
    {
        struct L { float a; };
        static_assert(sizeof(L) == 4, "the block's");
        L l = { 1.0 };
        sum += l.a;
    }
    {
        struct L { int a; int b; };
        static_assert(sizeof(L) == 8, "another block's");
        L l = { 1, 2 };
        sum += l.b;
    }
    for (int j = 0; j < 2; ++j) {
        struct T { float a; };
        T t = { 1.0 };
        sum += t.a;
    }
    static_assert(sizeof(L) == 12, "the file's again");
    L again = { 4, 5, 6 };
    out[i] = sum + outer.z + again.z;
}
