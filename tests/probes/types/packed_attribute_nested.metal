// EXPECT: valid
// DISASM-CAPTURE: (%_struct_[0-9]+) = OpTypeStruct %uchar %_arr_uchar_uint_4
// DISASM-MATCH-CAPTURED: OpTypeStruct %uchar $1 %uchar
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 9
// DISASM-MATCH: OpMemberDecorate %_struct_[0-9]+ 2 Offset 8
// DISASM-NO-MATCH: OpLoad %uint %[0-9]+ Aligned
// DISASM-MATCH: OpLoad %_struct_[0-9]+ %[0-9]+ Aligned 1
// DISASM-NO-MATCH: OpLoad %_struct_[0-9]+ %[0-9]+ Aligned [^1]
// An unpacked struct inside a packed one keeps its own inner layout (I.a stays at 4, so at 5 in N) and is stored
// with its members as bytes there. A packed struct inside an unpacked one sits at any byte (q at 1 in O).
struct I { uchar c; uint a; };
struct __attribute__((packed)) N { uchar c; I i; uchar d; };
struct __attribute__((packed)) Q { uchar c; uint a; };
struct O { uchar c; Q q; uint f; };
struct A { uchar c; Q q[3]; int z; };
struct K { uint v; };
struct IK { uchar c; array<K, 2> ks; };
struct __attribute__((packed)) NK { uchar c; IK i; };
static_assert(sizeof(N) == 10 && alignof(N) == 1, "unpacked in packed");
static_assert(sizeof(O) == 12 && alignof(O) == 4, "packed in unpacked");
static_assert(sizeof(A) == 20, "an array of a packed struct steps 5");
kernel void packed_attribute_nested(device N *n [[buffer(0)]], device O *o [[buffer(1)]], device NK *k [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    array<K, 2> ks = k[i].i.ks;
    k[i].i.ks[0] = ks[1];
    device I &r = n[i].i;
    r.a += 1u;
    I copy = n[i].i;
    n[i].d = copy.c;
    o[i].q.a = copy.a;
}
