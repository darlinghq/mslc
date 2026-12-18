// EXPECT: valid
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 1 Offset 1
// DISASM-MATCH: OpDecorate %_runtimearr__struct_[0-9]+ ArrayStride 5
// DISASM-MATCH: OpLoad %_struct_[0-9]+ %[0-9]+ Aligned 1
// DISASM-NO-MATCH: OpLoad %_struct_[0-9]+ %[0-9]+ Aligned [^1]
// packed after the closing brace, on a typedef of an unnamed struct (either side), and spelled __packed__, as Apple
// accepts them. A whole packed struct is loaded with the alignment packed left it, 1.
struct S { char c; float a; } __attribute__((packed));
typedef struct { char c; float a; } __attribute__((packed)) T;
typedef struct __attribute__((packed)) { char c; float a; } W;
struct __attribute__((__packed__)) U { char c; float a; };
struct __attribute__((packed)) V { char c; float a; } __attribute__((packed));
static_assert(sizeof(S) == 5 && alignof(S) == 1, "suffix");
static_assert(sizeof(T) == 5 && alignof(T) == 1, "typedef");
static_assert(sizeof(W) == 5 && alignof(W) == 1, "typedef, after struct");
static_assert(sizeof(U) == 5 && alignof(U) == 1, "__packed__");
static_assert(sizeof(V) == 5 && alignof(V) == 1, "both");
kernel void packed_attribute_suffix_and_typedef(device float *out [[buffer(0)]], device S *s [[buffer(1)]],
    device T *t [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    S copy = s[i];
    out[i] = copy.a + t[i].a;
}
