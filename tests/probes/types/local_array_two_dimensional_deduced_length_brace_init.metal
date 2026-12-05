// EXPECT: valid
// RUN: grid=1 local=1
// DIFFCHECK-FLOAT-RANGE: in 0 1
kernel void local_array_two_dimensional_deduced_length_brace_init(device float *o [[buffer(0)]], constant float *in [[buffer(1)]]) {
  float m[][2]{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
  int idx = int(in[0]);
  o[0] = m[idx + 1][1];
}
