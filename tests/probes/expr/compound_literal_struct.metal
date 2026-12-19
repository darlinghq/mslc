// EXPECT: valid
// DISASM-MATCH: OpCompositeConstruct %_struct_[0-9]+ %float_1 %int_2
// DISASM-MATCH: OpConstantComposite %_struct_[0-9]+ %float_5 %int_6
//
// C's compound literal of a struct, with and without the struct keyword and const: the temporary "F{...}" is.
// Apple: accepted, as an initialiser, an argument, a return value, an assignment source, a member access, an argument
// a template deduces from and a sizeof operand.
struct F { float a; int b; };
static float sum(F f) { return f.a + f.b; }
static F make() { return (F){ 3.0, 4 }; }
template <typename T> static float first(T t) { return t.a; }
constant F table = (F){ 5.0, 6 };
kernel void compound_literal_struct(device F *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    F f = (struct F){ 1.0, 2 };
    out[i] = (const F){ .a = sum(f), .b = 7 };
    out[i].a += sum((F){ 8.0 }) + make().a + (F){ 9.0, 10 }.b + (F){}.a + table.a;
    out[i].a += first((F){ 11.0, 12 }) + sizeof((F){ 1.0, 2 }) + sizeof (F){ 1.0, 2 };
    (F){ 1.0, 2 };
}
