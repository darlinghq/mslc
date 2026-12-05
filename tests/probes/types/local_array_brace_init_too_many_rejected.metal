// EXPECT: error excess elements in array initializer
kernel void local_array_brace_init_too_many_rejected(device float *o [[buffer(0)]]) {
  float c[2]{1.0, 2.0, 3.0};
  o[0] = c[0];
}
