// Copyright (C) 2026 Lubos Dolezel
// EXPECT: valid
// DISASM: OpSpecConstantOp

#include <metal_stdlib>
using namespace metal;

enum class Mode : uint { Enabled = 1u };
constant uint value [[function_constant(126)]];
constant Mode mode = Mode(value & 3u);

kernel void test(device uint* output [[buffer(0)]]) {
    output[0] = mode == Mode::Enabled ? 42u : 7u;
}
