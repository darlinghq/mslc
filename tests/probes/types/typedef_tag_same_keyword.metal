// EXPECT: valid
//
// A typedef that names a tag with the keyword it was declared with, before and after its definition. Apple:
// accepted.
union X { int a; float b; };
typedef union X XU;
struct Y;
typedef struct Y YS;
struct Y { int a; };
typedef struct Y YT;
kernel void typedef_tag_same_keyword(device XU *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    YS y = { 2 };
    YT z = y;
    out[i].a = z.a;
}
