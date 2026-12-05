// EXPECT: valid
// RUN: grid=1 local=1
// DIFFCHECK-FLOAT-RANGE: in 0 1
constant float weights[]{0.5, 0.25, 0.125, 0.0625};
constant float grid[][2]{{1.0, 2.0}, {3.0, 4.0}};
kernel void global_array_deduced_length_brace_init(device float *o [[buffer(0)]], constant float *in [[buffer(1)]]) {
  int idx = int(in[0]);
  o[0] = weights[idx + 2] + grid[idx][1];
}
