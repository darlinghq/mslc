// EXPECT: error cannot assign through a pointer to const
constant float table[4] = { 1, 2, 3, 4 };
float f(constant float *p) { p[0] = 1.0f; return *p; }
kernel void constant_array_pointer_store_rejected(device float *out [[buffer(0)]])
{
    out[0] = f(table);
}
