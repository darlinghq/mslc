// EXPECT: valid
// The union is as big as its largest alternative, aligned as its most aligned one, and a struct
// after it starts past it; the asserts are checked by Apple as well.
#include <metal_stdlib>
using namespace metal;

struct Wide {
    uchar a;
    union {
        half h;
        float3 v;
    };
    uchar b;
};
static_assert(sizeof(Wide) == 48, "union is as big as its largest alternative");

// The largest alternative (3 bytes) is not a multiple of the union's alignment (2): the union is 4 bytes, so b
// sits at 6 and the struct is 8. Taking the smallest alternative instead of the largest gives 6.
struct Odd {
    uchar a;
    union {
        half h;
        struct { uchar p, q, r; };
    };
    uchar b;
};
static_assert(sizeof(Odd) == 8, "union is as big as its largest alternative, rounded to its alignment");

kernel void union_anonymous_size_matches_apple(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = float(sizeof(Wide));
}
