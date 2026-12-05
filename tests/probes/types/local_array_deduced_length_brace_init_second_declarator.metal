// EXPECT: valid
// RUN: grid=1 local=1
// DIFFCHECK-FLOAT-RANGE: in 0 1
// The second declarator deduces its own length from a brace list.
kernel void local_array_deduced_length_brace_init_second_declarator(device float *o [[buffer(0)]], constant float *in [[buffer(1)]]) {
  float a = 1.0, b[]{10.0, 20.0, 30.0};
  int idx = int(in[0]);
  o[0] = a + b[idx + 1];
}
