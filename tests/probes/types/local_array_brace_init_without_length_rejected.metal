// EXPECT: error has no size and needs an initialiser list
kernel void local_array_brace_init_without_length_rejected(device float *o [[buffer(0)]]) {
  float c[];
  o[0] = 1.0;
}
