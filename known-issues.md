# Known issues

## simdgroup_matrix: every thread holds the whole matrix, and what is not lowered (#477)

**Status:** lowered 2026-12-15, with the limits below.

`simdgroup_float8x8`, `simdgroup_half8x8`, `simdgroup_matrix<T, 8, 8>`, `simdgroup_matrix<T, 8>`, the diagonal
constructor, `make_filled_simdgroup_matrix`, `simdgroup_load`, `simdgroup_store`, `simdgroup_multiply`,
`simdgroup_multiply_accumulate`, `operator*` and `operator*=` are MSL source that `src/simdgroup_matrix.cpp` puts in
front of a file naming one of the types. Every thread holds all 64 elements and does the whole load, product and
store itself; there is no subgroup operation and no cooperative matrix. Each `simdgroup_load` and `simdgroup_store` in a kernel
runs between two barriers, because on Apple a simdgroup's load or store is one step and here the threads run
apart: without them `load(C); multiply_accumulate; store(C)` applied the product several times, and one thread's
write just after a store was overwritten by a slower thread's store. The barrier is chosen at run time from the
`SubgroupSize` builtin: `OpControlBarrier` at Subgroup scope when the subgroup holds at least 32 threads (it then
orders a whole Apple simdgroup, whatever the other subgroups do), at Workgroup scope otherwise (a narrower
subgroup holds part of a simdgroup, so the whole threadgroup has to wait). Measured on the Apple GPU and matched bit
for bit on lavapipe by `tests/diffcheck/kernel/simdgroup_matrix_*.metal`: the load and store layout (stride, origin,
transpose), the product as `sum = c[r][c]; sum = fma(a[r][k], b[k][c], sum)` for k = 0 to 7, and the working type
(half only when all four matrices are half, float otherwise, converted to the result's type at the end).

What follows from that lowering:

- A simdgroup does 32 times Apple's arithmetic, and all its threads store the same 64 values to the same
  addresses. Threads that pass different arguments each get their own matrix, which Apple does not define.
- Apple needs whole simdgroups: with 8 or 16 threads in a threadgroup its product is partial (measured, wrong
  values). mslc gives the whole product for any group size.
- Capabilities: Int64 whenever load or store is used (the stride and origin are `ulong`), GroupNonUniform in
  every kernel of a file that names `simdgroup_load` or `simdgroup_store` anywhere (to read `SubgroupSize`), Float16 for a half matrix, and GLSL.std.450 `Fma`. No `SPV_KHR_cooperative_matrix`: lavapipe has no f32 shape, a device need not
  have one, and its multiply-add leaves the order and fusing to the driver.
- `simdgroup_float8x8 m;` is zero. On Apple it is uninitialised (a store of it writes nothing).
- An all-half product is a chain of half `Fma` instructions, which is what Apple computes (the same bits on an
  M1 Pro and on the Paravirtual device of the GitHub macOS runner). Whether a Vulkan driver fuses a half `Fma`
  is its own business: lavapipe on that runner computes it as a half multiply and a half add, and an all-half
  product then differs from Apple's by one half-precision ULP or more (CI run 49449813836: 0x4b66 for Apple's 0x4b67, which
  is exactly the unfused value). The float `Fma` was fused on both. `simdgroup_matrix_half_products` therefore
  compares the all-half forms on small integers, where every step is exact, and the fused half chain is pinned
  by the `simdgroup_matrix_multiply_half` probe; the same may hold for `fma()` on half operands in any kernel.
- The guarantee depends on the device's subgroup size.
  - 32 or more: a load or store needs control flow uniform over the subgroup. That is Apple's rule when the
    subgroup is exactly 32 threads and follows `thread_index_in_threadgroup`, which Vulkan does not promise
    (a 64-wide subgroup holds two simdgroups, and a divergent load is then undefined, as it would be under the
    Workgroup barrier). Only Mesa's KosmicKrisp on the Apple GPU, which reports 32, was measured: kernels whose
    simdgroups diverge match the Apple GPU there: a
    load and store in `if (sg == 0)`, a simdgroup that returns before the others load, an in-place accumulate
    with a simdgroup-dependent trip count, a simdgroup-dependent loop around a load (`sg` being
    `thread_index_in_threadgroup / 32`). That device runs a simdgroup in step anyway, so the run shows the
    subgroup barrier is valid and breaks nothing, not that it is needed.
  - Fewer than 32 (lavapipe: 4): the Workgroup barrier needs control flow uniform over the whole threadgroup.
    The four shapes above are undefined there: on lavapipe they give wrong values (measured), and another driver
    may hang. Nothing checks for this at compile time: mslc has no uniformity analysis, for these barriers or for
    a `threadgroup_barrier` the source writes. Uniform kernels, the in-place ones included, match on lavapipe.
  - Memory shared between threadgroups is not ordered, as on Apple.
- In a vertex or fragment function no barrier is emitted (SPIR-V has a control barrier in compute only), so a
  load or store there is not ordered against the other invocations. Apple compiles it; so does mslc.
- Cost on lavapipe, measured through diffcheck on an idle machine: 16 products in one kernel 4 s for the whole run
  (1 product 3 s, most of it the harness), the 8-round in-place kernel 3 s. Each barrier is a load of the builtin, a compare, a
  branch and the two `OpControlBarrier` instructions: a store-only kernel grew from 3552 to 4044 bytes.

Apple accepts and mslc refuses, each with a diagnostic (probes `simdgroup_matrix_*_rejected`):

- `m.thread_elements()`. On Apple it is the `vec<T, 64>` one thread holds, of which a 32-thread simdgroup fills
  components 0 and 1 per thread, in a device order (thread 0 has elements 0 and 1, thread 1 has 2 and 3, thread 2
  has 8 and 9, thread 8 has 4 and 5). There is no such view when every thread holds the whole matrix.
- `simdgroup_bfloat8x8` and `simdgroup_matrix<bfloat, 8, 8>`: mslc has no bfloat.
- `simdgroup_matrix<T, 8, 8>` with T or a size that is not written out (`typedef float real;`, a template
  parameter, a named constant): the template-id is resolved from its tokens.
- `simdgroup_load` and `simdgroup_store` on a kernel's `threadgroup T* [[threadgroup(n)]]` argument: a helper's
  threadgroup pointer parameter takes a threadgroup local array only. A threadgroup local array works, whole:
  `simdgroup_load(m, tg + 8, 32)` and `&tg[8]` are refused (an offset into a local array is not a pointer argument
  for any function). `matrix_origin` reaches the same elements: `simdgroup_load(m, tg, 32, ulong2(8, 0))`.
- A matrix reached by a computed index, `simdgroup_load(m[i + 1], a)`: the argument would be evaluated twice to
  choose the overload. `m[i]`, `m[2]`, `s.m`, `s.more[i]` and `ss[1].more[i]` work; an element of an array of
  vectors does not bind a reference among overloads either.
- A function of the file's own named like a library one beside `using namespace metal`
  (`void simdgroup_load(thread simdgroup_float8x8&, device int*)`): the call is ambiguous here, and Apple overloads
  across the two. A matrix argument that is a call of a template, `simdgroup_store(twice(m), o)`, hits the
  argument-dependent lookup refusal.
- `using metal::simdgroup_matrix;` and then the unqualified template-id.
- `simdgroup_float8x8 m{v};` (the braced diagonal) and `simdgroup_float8x8 n(m);` (a copy in parentheses): a braced
  constructor call and a copy through a constructor are not lowered for any struct. `m(v)`, `n = m` and `m{}` work.
- `simdgroup_load(m, a, 16, {8, 0})`: a braced list as an argument is not lowered. `ulong2(8, 0)` and `8` work.

- An offset from a conditional pointer, `g((c ? w : r) + 1)`, where `g` is overloaded: Apple ranks it by the arms'
  common type; mslc ranks `a + n` and `&a[i]` by one buffer and refuses this (the same holds outside simdgroup code).
- A member function of the file's own named `thread_elements`, called with `.`, in a file that uses the matrix
  types: the refusal above is made on the name.
- A file that uses `simdgroup_matrix` or `make_filled_simdgroup_matrix` as a name of its own (anywhere without
  `<` after it, as a variable's declaration has it) and also as the library's template: the name is then left to
  the file everywhere. The aliases still work.

mslc accepts what Apple rejects: `threadgroup simdgroup_float8x8 m;` (Apple: the default constructor is deleted
in threadgroup memory; a threadgroup scalar of any struct with a defaulted constructor is accepted the same
way), `device simdgroup_float8x8*` as a buffer, and `m.__elements` (Apple's storage
member is private). `alignof(simdgroup_float8x8)` is 4 here and 256 on Apple; `sizeof` agrees (256, half 128).

## Found while lowering simdgroup_matrix, not fixed (#477)

- A member's constructor is not run when the enclosing struct is default-constructed:
  `struct A { float x; A() { x = 5; } }; struct B { A a; }; B b;` leaves `b.a.x` zero, and so does `B b[2];`.
  Apple gives 5. `B b = {};` and, where `B` itself declares constructors, `B()` and an array of `B` are refused.
- `OpCapability Int64` is emitted twice by a kernel with a `ulong` loop variable or a helper with a `ulong`
  parameter. spirv-val accepts the duplicate.

## determinant: overflow gives NaN where Apple gives an infinity, and the 4x4 cancellation order differs

`determinant` lowers to GLSL.std.450 `Determinant`. When a product overflows (a 2x2 or 3x3 float
matrix of values near 1e30, a half 4x4 near 1e2) Apple answers a signed infinity and mslc answers NaN
(inf - inf). For ordinary values the two backends expand in different orders, so a result that cancels
differs by tens of ULP (a float 4x4 by up to ~150). Both agree bit-for-bit on exactly representable
inputs (`tests/diffcheck/determinant_transpose_kernel.metal`). Matching Apple would need Apple's own
expansion order and operation fusing, which is not known.

## Matrix arithmetic beyond *, +, - and / by a scalar (#482)

`m + m`, `m - m` (one type), `m / s` (the matrix's own component type, not an int or a half beside a float matrix),
`m += m`, `m -= m` and `m /= s` (the scalar converts, as for `*=`) are lowered column by column. Apple rejects the
rest, and mslc rejects them with its own message: unary `-` and `+`, `m + s`, `m - s`, `s / m`, `m / m`, `m == m`,
`m != m`, `m *= m`, `m /= m`, `++m` and `--m`, and two matrices of different component types. Nothing Apple accepts on a
matrix is left unlowered by this list. The `/` and `/=` forms use the vector divide per column, so they carry the
divide rounding of #389 for half.

## Simdgroup attributes see the device's subgroup, not Apple's 32

`[[thread_index_in_simdgroup]]`, `[[simdgroup_index_in_threadgroup]]`, `[[threads_per_simdgroup]]` and
`[[simdgroups_per_threadgroup]]` lower to the Vulkan builtins SubgroupLocalInvocationId, SubgroupId, SubgroupSize and
NumSubgroups, with the GroupNonUniform capability declared only when one is used. Apple's simdgroup is always 32 wide;
Vulkan's subgroup is whatever the device runs (lavapipe reports 16). A kernel that assumes 32 lanes reads the device's
width. Compare `group * width + lane`, not `width`, across the two: that is the thread's index in its threadgroup on
either. Apple takes the four in one function in a single type, uint or ushort, and mslc diagnoses a mix. Apple takes
`thread_index_in_simdgroup` and `threads_per_simdgroup` in a fragment function too; the other two are kernel only.
`[[thread_index_in_quadgroup]]` (`SubgroupLocalInvocationId & 3`, kernel and fragment), `[[quadgroup_index_in_threadgroup]]`
(`LocalInvocationIndex >> 2`), `[[quadgroups_per_threadgroup]]` and `[[dispatch_quadgroups_per_threadgroup]]` (both
`ceil(workgroup size / 4)`) and `[[dispatch_simdgroups_per_threadgroup]]` (`NumSubgroups`) are lowered the same way, and
Apple takes the quadgroup ones in one type, and `dispatch_simdgroups_per_threadgroup` in one type with the simdgroup attributes (the two groups may differ). On Apple, `quadgroups_per_threadgroup` is the
size of the threadgroup this thread is in, so a partial last threadgroup of a `dispatchThreads` reports fewer (grid 14,
threadgroup 6: 2 in the full ones, 1 in the last), while `dispatch_quadgroups_per_threadgroup` is ceil(6 / 4) = 2
everywhere. mslc cannot see a partial threadgroup (Vulkan dispatches whole ones and the shader masks the rest,
`_masksGridSize`), so it returns the dispatch value for both: a kernel reading `quadgroups_per_threadgroup` in a
partial last threadgroup differs. Same for `dispatch_simdgroups_per_threadgroup` against `simdgroups_per_threadgroup`
(both `NumSubgroups` here). Probes: `tests/probes/builtins/quadgroup_*.metal`; diffcheck with a uniform dispatch:
`tests/diffcheck/kernel/quadgroup_attributes.metal`, `tests/diffcheck/graphics/quadgroup_lane.metal`.
Apple's rule that `[[thread_position_in_grid]]` and its siblings agree in width ("all scalar or all vectors of the same
size") is not checked by mslc.

## simd_* reductions, scans, votes and broadcasts

`simd_sum`, `simd_product`, `simd_min`, `simd_max`, `simd_and`, `simd_or`, `simd_xor`, the four `simd_prefix_*` forms,
`simd_all`, `simd_any`, `simd_is_first`, `simd_broadcast` and `simd_broadcast_first` lower to the SPIR-V
GroupNonUniform instructions over the Subgroup scope, each declaring only the capability it needs. They take 8, 16
and 32-bit integers, half and float, and their vectors, as Apple does; a bool and a 64-bit type are refused, as Apple
refuses them. Differences from Apple, none of which `spirv-val` can see:

- The subgroup is the device's, not Apple's 32 lanes. A reduction sums the lanes of the device's subgroup, so a kernel
  whose result depends on there being 32 gets a different answer on a narrower or wider one. The probes were compared
  with `--grid 4 --local 4`, which keeps every thread in one subgroup on both sides.
- The first lane of `simd_prefix_exclusive_sum` of a float is -0.0 on Apple and +0.0 here. An integer one is 0 on both.
- Not compared: a NaN operand of `simd_min` and `simd_max`, and calls under divergent control flow (Vulkan's
  reconvergence guarantees are the device's).

## simd_shuffle*, simd_ballot, quad_broadcast, quad_shuffle_xor

`simd_shuffle`, `simd_shuffle_up`, `simd_shuffle_down`, `simd_shuffle_xor` and `simd_ballot` lower to
GroupNonUniformShuffle, ShuffleRelative and Ballot over the Subgroup scope; `quad_broadcast` and `quad_shuffle_xor`
lower to OpGroupNonUniformQuadBroadcast and QuadSwap (Quad capability) and need an integer literal from 0 to 3 for the
lane, because those instructions take a constant (`quad_shuffle_xor` of 0 is the value itself). Values matched Apple's
GPU on lavapipe with `--grid 4 --local 4` for everything but the relative shuffles. Known differences:

- `simd_shuffle_up` and `simd_shuffle_down` of a lane whose source lies outside the subgroup: Apple returned the
  thread's own value in the cases tried; Vulkan leaves it undefined, and mslc does not emulate Apple's. Not compared.
- `simd_ballot` returns `ulong` here; Apple returns `simd_vote`, which converts to `ulong` only by an explicit cast, so
  `ulong b = simd_ballot(p);` (the form in `simd.metal`) is rejected by Apple and accepted by mslc. The mask has 64 bits
  but only the device's subgroup width of them can be set.
- `simd_active_threads_mask`, `quad_ballot` and `quad_active_threads_mask` return `ulong` too (the quad ones the four
  bits of the thread's quad).

## Rotates, fills and the rest of the quad group

`simd_shuffle_rotate_up/down`, `simd_shuffle_and_fill_up/down` (with and without the modulo), `quad_shuffle`,
`quad_shuffle_up/down`, `quad_shuffle_rotate_up/down`, `quad_shuffle_and_fill_up/down`, `quad_broadcast_first`,
`quad_is_first`, `quad_all`, `quad_any`, `quad_ballot`, `quad_active_threads_mask`, `quad_sum`, `quad_product`,
`quad_min`, `quad_max`, `quad_and`, `quad_or`, `quad_xor` and the four `quad_prefix_*` forms lower, and `quad_broadcast`
and `quad_shuffle_xor` take a lane that is not a literal. The Vulkan features they need:

- Rotates, fills, `quad_shuffle*`, `quad_broadcast_first` and the non-literal lanes: `GroupNonUniformShuffle` only.
  They compute the source lane from `SubgroupLocalInvocationId` (and `SubgroupSize` for the simdgroup forms) and
  shuffle, so `GroupNonUniformRotateKHR` (`VK_KHR_shader_subgroup_rotate`) is not used. The two builtins are added
  to the interface of an entry point whose module calls one of these. A modulo has to be a power of two, as Apple's
  is (2, 4, 8, 16 or 32; 2 or 4 for a quad).
- `quad_sum` and the other quad reductions: `GroupNonUniformClustered` (a clustered reduction of size 4).
- `quad_prefix_*`: a shuffle per lane of the quad, combined in lane order over the active lanes; the exclusive form's first lane is the identity: 0 or 1, and -0.0 for a float
  sum, as on Apple (`quad_ops.metal` compares signed zeros).
- `quad_all`, `quad_any`, `quad_is_first`, `quad_ballot`, `quad_active_threads_mask`: `GroupNonUniformBallot`.

`tests/diffcheck/kernel/quad_ops.metal` matched an Apple GPU on a quad of four threads (integers, floats of exact
values, `short`, `uint2`), including the vote masks (`ushort(quad_ballot(..))` compiles on both) and scans, reductions,
votes and broadcasts under divergent control flow, where the scans and reductions skip the inactive lanes.
`tests/diffcheck/kernel/simd_rotate_fill.metal` writes whether each simdgroup result equals the formula in terms of
`simd_shuffle` for the group's own size (32 on Apple, the device's under lavapipe, 4 here), and both write 1. Not
compared: the shuffles, rotates and fills that read a lane that is inactive (Apple and Vulkan both leave that
undefined) and the float quad scans' rounding (the adds run in lane order, which Apple's may not).

`quad_is_helper_thread` and `simd_is_helper_thread` lower to the fragment stage's `HelperInvocation` input builtin (needing no subgroup
capability) and constant `false` in vertex and kernel functions, matching Apple (`tests/diffcheck/graphics/quad_is_helper_thread.metal`, `simd_is_helper_thread.metal`,
`tests/diffcheck/kernel/quad_is_helper_thread_compute.metal`). After `discard_fragment()`, Apple demotes the
fragment to a helper thread so `quad_is_helper_thread()` returns `true` for it; `mslc` lowers `discard_fragment()`
to `OpKill`, and `BuiltIn HelperInvocation` reflects entry status rather than `OpIsHelperInvocationEXT`, so
`quad_is_helper_thread()` (and `simd_is_helper_thread()`) after `discard_fragment()` in a quad does not match Apple.

`simd_vote` and `quad_vote` are lowered as enum-like tags over `ulong` and `ushort` (`.all()` and `.any()` follow Apple's
measured values, `tests/diffcheck/kernel/simd_quad_vote.metal`). `mslc` accepts some conversions Apple rejects (`ulong(quad_vote)`,
`uint(simd_vote)`, `==` between votes), and a template parameter deduced from a vote is refused like any enum.
`thread auto& r = vote;` is refused as an auto reference to an enum. `declareSubgroupLaneInputs` does not scan
instantiated template bodies, so a subgroup builtin that needs `SubgroupSize` or `SubgroupLocalInvocationId` (`simd_vote.all()`,
`quad_shuffle`) and is called only inside a function template yields a module that fails `spirv-val`; call it from the kernel
or a non-template helper as well.

## Texture atomics

`atomic_fetch_add/sub/and/or/xor/min/max`, `atomic_exchange`, `atomic_compare_exchange_weak`, `atomic_load` and
`atomic_store` lower on an `access::read_write` texture of `int` or `uint` (texture1d, texture1d_array, texture2d,
texture2d_array, texture3d and texture_buffer; not a depth, multisampled or cube kind, which Apple's library has no
atomics for), as OpImageTexelPointer and an OpAtomic* on the first channel. Apple declares them only there, takes
the value first in `atomic_store(value, coordinate [, layer])`, takes no memory order, and rejects a signed coordinate.
They return `(old, 0, 0, 1)` and `compare_exchange_weak` keeps the other three channels of `expected`; both matched
Apple on a `texture_buffer`.

- Vulkan wants the image of an atomic to be R32ui or R32i, so a texture an atomic is called on is declared with that
  format (the other textures stay `Unknown`) and its reflection entry has `"storage_format": "R32ui"` or `"R32i"`. The
  host has to bind a view of that format; Apple takes whatever format the texture has.
- Only an entry point's own texture parameter works: a texture passed to a helper function loses the format, and the
  call is refused.
- Values were compared against Apple's GPU on lavapipe for `texture_buffer` (`--grid 1`) and `texture2d`
  (`tests/diffcheck/kernel/texture_atomic_assign_order.metal`, `--grid 16`); `diffcheck` seeds a one-component
  R32 image (`uint1`/`int1`, with `MTLTextureUsageShaderAtomic` on Apple) for any writable texture declared `R32ui`
  or `R32i`. Coordinate and layer arguments of 1D, 3D and array texture atomics are checked by `spirv-val` and the
  disassembly, not by values. Several threads that compare-exchange one texel race, and Apple's lockstep order is
  not reproduced.
- A texture of 16-bit or 64-bit elements has no atomics in Apple's library either.

## Pointer locals: device, constant, thread and threadgroup

A `device` or `constant` pointer local (`device const float* p = in + i;`, `auto p = in + i;`, `p += n`, `++p`,
`p = c ? a : b`, `p != end`, `p[i]`, `*p`, `p->m`, `p->x` on a vector pointer (read, or written with `=`, `op=`, `++`), `*p++`, `*--p`, `*(p + n)`,
`(p - 1)[0]`, `(p - 1)->m`, passing `p` or `p + n` to a helper) is a Function variable holding a
PhysicalStorageBuffer pointer to one element; a pointer-valued expression that is not a name (`p - 1`, `p++`) is
bound for the one access that uses it (`tests/diffcheck/kernel/pointer_local_forms.metal` agrees with Apple).
A `thread` or `threadgroup` pointer local into a one-dimensional local array, a threadgroup variable, or a
`[[threadgroup(n)]]` kernel argument (`thread float* p = &local[1];`, `threadgroup float* p = sh + 1;`,
`auto q = &local[2];`, `p = q`, `p += n`, `++p`, `p = c ? &a[0] : &a[5]`, `p != e`, `p - a`, `p[i]`, `*p`, `*p++`,
`p->m`, `p->x = ...`) lowers as that array binding fixed at declaration plus an int offset variable
(`tests/diffcheck/kernel/pointer_local_thread_array.metal`, `tests/diffcheck/kernel/pointer_local_threadgroup_array.metal`).
Not lowered, though Apple accepts them: an uninitialised thread/threadgroup pointer local, a pointer to a scalar or
2D row, reassigning or selecting between two different local arrays, passing a thread/threadgroup pointer local to
a helper, returning or storing a pointer local in a struct, a `thread`/`threadgroup` pointer into a `metal::array`,
an array of pointers, a pointer to a pointer, `p - q` on buffer pointers, a
comparison with `nullptr` or a null pointer, `*p++` on a kernel buffer pointer parameter (a pointer local takes it),
a `bool` pointee on a buffer pointer, and a conditional whose arms assign or can trap on buffer pointers (both arms are evaluated).

## Casts to device and constant pointers (#483)

A C-style cast to a `device` or `constant` pointer is a pointer expression, lowered wherever a pointer local or a
helper's pointer argument is: `(device const uint*)(buf + ref)`, `(device const float*)((device const char*)src + off)`,
`*((device const half4*)(w + i))`, `((device S*)p)->m`, `auto q = (device T*)p`, `p = (device T*)q`, and a store
through one. The operand is another device or constant pointer in the same address space (an OpBitcast between
PhysicalStorageBuffer pointers: the address is kept, and a load or store carries the target's natural alignment, as
Apple assumes) or a scalar integer (`(device const uint8_t*)p.in` with `ulong in`: OpConvertUToPtr of the integer widened
to 64 bits). `tests/diffcheck/kernel/pointer_cast_forms.metal` and `pointer_cast_uses.metal` agree with Apple; the
integer operand is checked by its disassembly, since the harness has no buffer address to pass.

A load or store through a cast at a misaligned address (`*(device const ushort*)(r + 1)`) is emitted with the
target's natural alignment. It is undefined in the source: Apple aligns the address down, lavapipe reads the true bytes.

Not lowered, though Apple accepts them: a cast to a `thread` or `threadgroup` pointer (`(threadgroup float*)shmem`
over a `[[threadgroup(0)]]` char argument, `(const thread char*)&local + 8`; Vulkan has no reinterpretation of
Workgroup or Function storage), a pointer cast used as anything but a pointer (`(ulong)ptr`, a comparison with an integer),
a bool, atomic or matrix pointee, a cast to `void*` or to a reference (`(device S&)*p`), and the named casts
`reinterpret_cast<device T*>(p)` and `const_cast<device T*>(p)`. Apple refuses a cast between address spaces and
from a float; so does mslc.

## Assignment sequencing follows C++17

The right operand of `=` and of the compound operators is evaluated before the left (what Apple does), when either side
has a call of a program function, an atomic (free or a texture method), `++`, `--` or a nested assignment: `*p++ = *p`, `q[0] = *q++`,
`*r++ += *r`, `base[bump(c)] = bump(c)`, `v[0].yz += (v--)->xw` and `r[... t.atomic_fetch_add ...] = t.atomic_fetch_add(...)`
match Apple by value (`tests/diffcheck/kernel/pointer_local_order*.metal`, `tests/diffcheck/kernel/texture_atomic_assign_order.metal`).
An assignment without such a side effect keeps its operand order, which nothing can observe. The value of an assignment to an element is read from the address the store used.
## atomic_float needs VK_EXT_shader_atomic_float

`device atomic_float*` lowers: load, store, exchange, compare_exchange_weak (on the float's bits, as Metal's
memcpy comparison), `fetch_add` (`OpAtomicFAddEXT`, capability `AtomicFloat32AddEXT`, extension
`SPV_EXT_shader_atomic_float_add`) and `fetch_sub` (the add of the negated value). A module that uses them
needs `shaderBufferFloat32Atomics` and `shaderBufferFloat32AtomicAdd`; a consumer (indium) must enable the
extension and those features, and diffcheck's vkhost enables them where the device has them. Refused: an `atomic_float` struct member or threadgroup variable (Metal 3 allows
device memory only), and min, max, and, or and xor, which Apple does not declare for it.

`atomic_compare_exchange_weak_explicit` on an `atomic_float` follows Apple: the desired value is written only when
the bits match, and success is reported by an unordered float equality of the old value and expected, so `+0`
against `-0` and a stored NaN report success with the memory unchanged (`tests/diffcheck/kernel/atomic_float_compare.metal`
compares every pair of special values with an Apple GPU).

## atomic_thread_fence (#494)

`atomic_thread_fence(flags, order, scope)` lowers to `OpMemoryBarrier` with AcquireRelease over the memory the flags
name (Vulkan disallows SequentiallyConsistent). `memory_order_relaxed`, `mem_none` and `thread_scope_thread` order
nothing and emit nothing. Only `memory_order_relaxed` and `memory_order_seq_cst` exist in Metal 3.2; the Metal 4.1
`memory_order_acquire`, `release` and `acq_rel` are refused, and so are flags and scopes held in a variable rather
than named at the call. `mem_threadgroup_imageblock` and `mem_object_data` are accepted by the fence and by both
barriers and add no memory semantics, because a kernel has no such memory.

The fence is accepted at any `-std`, where Apple declares it only from Metal 3.2 (mslc does not model the language
version). A `mem_flags(...)` cast, a `const mem_flags f` variable (reported as an undeclared type), a `constant
memory_order` variable as the order and `atomic_thread_fence` as an arm of a `?:` are refused; Apple takes the first
three.

## Missing math builtins found by the 2026-11-30 sweep

`sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh` now lower to the GLSL.std.450 instructions of the
same name (probes `math_<name>`). `radians`, `degrees`, `cbrt`, `hypot`, `isgreater`/`isless` and kin,
`log1p`, `expm1`, `erf`, `tgamma`, `remainder` and `remquo` are not MSL: Apple's compiler reports them
undeclared, and `sign` of an integer is ambiguous there, so mslc rightly refuses them. Still refused by
name, though Apple accepts them: `ilogb` (`ldexp`, `frexp`, `modf`, `nextafter`, `length_squared` and
`distance_squared` lower now); `simd_shuffle_rotate_*`, `simd_shuffle_and_fill_*`, `simd_active_threads_mask`, and the `quad_*` functions other than `quad_broadcast` and `quad_shuffle_xor`. Each is refused loudly, not miscompiled.

name, though Apple accepts them: `simd_shuffle_rotate_*`, `simd_shuffle_and_fill_*`, `simd_active_threads_mask`, and the `quad_*` functions other than `quad_broadcast` and `quad_shuffle_xor`. Each is refused loudly, not miscompiled.


`isnan`, `isinf`, `isfinite`, `isnormal`, `signbit`, `isordered` and `isunordered` lower to a bool or boolN
(probes `math_classify_*`; `isordered` and `isunordered` are built from `OpIsNan`, as `OpOrdered` needs the
Kernel capability); an integer argument is refused, as Apple refuses it as ambiguous. `log10`, `exp10`,
`tanpi`, `copysign` and `fdim`, `[[threadgroups_per_grid]]`, `[[sample_id]]` and `enum class` lower too; see the
sections below.

`sinh` and `cosh` are composed from `Exp` (an overflow-free form above 1, the Taylor series below), not lowered to
the GLSL.std.450 instructions: a driver forms the two exponentials separately, so the instructions overflow to
infinity for an argument of 89 (the float result is finite, about 2.2e38, up to 89.4) and are not accurate near zero
(sinh(1e-7) came back 19% off on lavapipe). `tanh`, `asinh`, `acosh` and `atanh` still use the instructions, and
differ from Apple by a few ULP on NVIDIA and, on lavapipe, near zero and for arguments near the float maximum.
A half `tanh`, `asinh`, `acosh` or `atanh`, and `pow` or `atan2` of a half beside an integer (`pow(7.5h, 2)`), is
computed in float and narrowed, as Apple does (probe `math_half_widened`, diffcheck `half_math_widened`): in half
`asinh(3000h)` overflowed to infinity (Apple 8.70) and `atanh(1e-4h)` came back 0. Other mixed half and float
calls (`mix(half3, half3, float)`) still compute in half, up to a half ULP off Apple. `ldexp(floatN, uintN)` is
refused, as Apple has no overload for it: a vector exponent has to be an `intN`.
Still differing from Apple on half: `acosh` below 1 (mslc -inf, Apple NaN), and `asinh`/`atanh` of `-0h` and of subnormals.

`absdiff`, `addsat`, `subsat`, `mul24`, `mad24`, `ctz`, `min3`/`max3`/`median3` and `fmin3`/`fmax3`/`fmedian3` now lower
(`emitIntegerBuiltin`); an Apple GPU diffcheck run agreed on integer edge inputs (0, INT_MIN/MAX, UINT_MAX) for 8/16/32-bit
types. Not verified: float NaN and signed-zero operands of the 3-operand forms, and 64-bit `addsat`.

`popcount`, `clz`, `ctz` (64-bit too), `reverse_bits`, `extract_bits` and `insert_bits` lower on every width (`tests/diffcheck/kernel/bit_builtins*.metal` agree with an Apple GPU on edge inputs). Vulkan takes the underlying instructions on 32-bit operands only, so a narrow value is widened and a 64-bit one split into words or shifted and masked. `abs` of an unsigned integer is the identity. Out-of-range `extract_bits`/`insert_bits` fields (offset + width past the type) are undefined in Metal and were not compared. On the Apple GPU a signed `extract_bits` with a literal zero width returned garbage in one run, against the spec's zero; mslc returns zero, so a diffcheck mismatch there is Apple's. `hadd`, `rhadd`, `mulhi` and `madhi` lower on every width too (`tests/diffcheck/kernel/mulhi_hadd*.metal` agree with an Apple GPU); a 64-bit `mulhi` is built from 32-bit extended multiplies. `rotate` and `madsat` lower on every width as well (`tests/diffcheck/kernel/rotate_madsat*.metal`, same Apple GPU agreement). `mul24`/`mad24` lower on 32-bit operands and on 8 and 16-bit scalars, which Apple promotes to int (the result is an int; `tests/diffcheck/kernel/mul24_mad24.metal` agrees with Apple). Narrow vectors have no overload on Apple and are refused, and 64-bit is ambiguous there too. Still refused: `interleave`/`deinterleave`.

The new probes pin the instruction, not values. A `tools/diffcheck` run against the Apple GPU agreed to
about 1e-7 absolute, but the oracle's `sinh` (lavapipe; Vulkan only requires the precision of the defining formula, so another driver can show the same cancellation) is not accurate near zero (`sinh(0)` came back as
-3e-8, tens of ULP off at 0.03), so the ULP bound the table lists (4) cannot be met by that oracle.

`ilogb`, `divide` (also `fast::` and `precise::`), the alternative operator tokens (`not`, `and`, `or`, `xor`,
`bitand`, `bitor`, `compl`, `not_eq`, `and_eq`, `or_eq`, `xor_eq`: `not(x)` is `!x`, not a function) and the unorm10a2
and unorm565 pack and unpack functions now lower, each agreeing with an Apple GPU in `tests/diffcheck/kernel`
(`ilogb`, `divide`, `pack_unorm10a2_565`). `ilogb` of a zero, a float denormal and a NaN is INT_MIN and of an
infinity INT_MAX, as Apple has it. `divide` is an exact `OpFDiv` where Apple's is the fast quotient, which differs by
a unit in the last place and is undefined for an infinity or a huge operand, so diffcheck holds it to 3 ULP and the
kernel compares the moderate and wide profiles only. The `unpack_unorm565_*` functions multiply by 1 / max as Apple
does, one ULP away from the correctly rounded quotient the other unpack functions give. `pack_*_to_snorm10a2` and
`unpack_snorm10a2_*` are Metal 4 and stay refused.

Gaps left in these: the pack functions round the float product `f * max` before `roundeven`, where Apple rounds the
exact product, so a value one ULP either side of a (k + 0.5) / max tie can land one step apart (unorm10a2: 1361 of 3069
such values differ by one; the existing `pack_float_to_unorm4x8` and `unorm2x16` have the same mismatch). `constexpr int c =
ilogb(8.0f)` and `constexpr float c = divide(..)` are accepted, where Apple rejects them as not constant expressions.
`fast::ilogb`, `precise::ilogb` and `sizeof(pack_*(..))` are refused, though Apple accepts them. A helper named `divide`,
`ilogb` or one of the field-pack functions is refused only for a call that also matches the library overload.

That call-time check is not Apple's overload ranking, which it does not model. It accepts silently where Apple reports an
ambiguous call: `uint divide(uint, uint)` called as `divide(1, 2)` and `uint ilogb(uint)` called as `ilogb(1)` call the helper,
because the check ranks int to uint above int to float. It refuses loudly where Apple resolves to one overload: a helper
`float divide(float, float)` called with half arguments, a template helper `T divide(T, T)`, `int ilogb(float)` called with
half, `int ilogb(int)` called with a float, a template `ilogb`, a helper `uint unpack_unorm*(uint2)` called with a scalar
`7u`, a helper `uint pack_*(uint2)` called with a `float4` or `half3`, and a helper named `ilogb` beside a `fast::ilogb` call.

## log10, exp10, tanpi, copysign and fdim are composed, and differ from Apple at the edges

GLSL.std.450 has none of them, so they are built from `Log2`, `Exp2`, `Tan`, sign-bit operations and
`OpSelect` (probe `math_log10_exp10_tanpi_copysign_fdim`, values in `tests/diffcheck/composed_math_kernel.metal`;
half is computed in float and narrowed). Measured against the Apple GPU through `tools/diffcheck`:

- `log10` and `exp10` agree within the 4 ULP of `ULP_BOUNDS`; they are `log2(x) * log10(2)` and
  `exp2(x * log2(10))`, so a result that is exactly representable (`log10(1000)`, `exp10(3)`) can be
  a ULP off where Apple's is exact. `exp10` of a large argument overflows to infinity slightly early
  or late for the same reason.
- `tanpi` reduces the argument by `x - rint(x)` first and returns +-infinity at a half, as Apple does.
  Apple's own `tanpi` is about 50 to 100 ULP out (`tanpi(0.25f)` is 0.9999972); mslc is within a few ULP
  of the true value, so the two differ by that much and the probe's bound is 128 ULP. `tanpi(+-0)` keeps its sign.
- `copysign` is bit-exact, including a NaN's and a zero's sign. `fdim(x, y)` is `x - y` for `x > y`, +0
  otherwise, and NaN when either is NaN; both are bit-exact against Apple.

## pow, powr, atan2 and fract at zeros, infinities and NaN (#493)

GLSL.std.450 `Pow` is undefined for x < 0 and for x = 0 with y <= 0, `Atan2` for x = y = 0, and a driver's
answer for the rest of C99's table varies, so these four are composed (`emitComposedMath`; a half is computed
in float and narrowed) and measured against the Apple GPU over every pair of 16 special values
(probes `math_pow_c99_special_cases`, `math_powr_zero_base`, `math_atan2_apple_quadrants`,
`math_fract_half_below_one`). Apple, safe math, and mslc now agree on:

- `pow` is C99's: `pow(-2, 3)` is -8, `pow(-2, 2.5)` NaN, `pow(0, 0)`, `pow(NaN, 0)`, `pow(1, NaN)`, `pow(-1, +-inf)` are 1,
  `pow(+-0, y < 0)` is +inf (-inf for an odd integer y on -0), `pow(-inf, 3)` is -inf, `pow(-inf, 0.5)` is +inf.
  It costs about 30 instructions where GLSL's is one. A `Pow` with a constant exponent is not special-cased.
- `powr`: NaN for x < 0, for `powr(+-0, 0)` and for `powr(+-0, NaN)`; +inf for `powr(+-0, y < 0)`.
- float `atan2(y, x)` is Apple's `atan(y / x)` plus or minus pi for x < 0: `atan2(3, -0.0)` is -pi/2 (C99: +pi/2),
  `atan2(-0.0, -3)` is +pi (C99: -pi), and `atan2(0, 0)` and `atan2(inf, inf)` are NaN. Half `atan2` is C99's in Apple
  (`atan2(0, 0)` is 0, `atan2(-0.0, -3)` is -pi) and mslc matches that, with the undefined (0, 0) selected.
- half `fract(-1e-5h)` is 0.99951171875, not the 1.0 that `x - floor(x)` rounds to. A float fract stays `x - floor(x)`:
  Apple's `fract(-1e-10f)` is 1.0.

What differs and was left alone:

- `fract(+-inf)` is 0 in Apple's safe math, NaN in its fast math for float and 0.99951171875 in fast math for half. mslc
  gives NaN (float) and the clamped half; the default of Apple's compiler is fast math, so the plain `Fract` is kept.
- `atan2` and `atan` of a tiny ratio (3e-10) are 2e-5 relative off Apple's, and `atan2(-3, -3)` about 14 ULP: lavapipe's `Atan`.
  `math_atan2_apple_quadrants` allows 1024 ULP for float for that reason; the special values it pins are off by whole
  units. Not a lowering matter.
- Apple's float `atan2(y, x)` divides as `y * (1 / x)` with the reciprocal flushed, so for |x| above about 8.5e37 it answers
  0 or +-pi (`atan2(1e38, 1e38)` is 0) and `atan2(inf, 3e38)` is NaN. mslc gives the true value (0.785, pi/2). Not emulated.
  `fast::atan2(+-inf, 1e38)` is NaN on Apple and +-pi/2 in mslc, the same reciprocal flush. `metal::precise::atan2` is C99's
  in Apple and keeps `Atan2` (probe `math_precise_atan2_c99`).
- A `pow` with a constant argument (`pow(2.0f, 3.0f)`, `pow(x, 2.0f)`) is neither folded nor special-cased, and costs about
  30 instructions per call. A subnormal base reads as zero in lavapipe's `Pow` (driver).
- `pow(x < 0, y)` on Apple is itself a few ULP off (`pow(-3, 2)` is 8.999998); the probes use the tool's default bound.
- The other items of the same sweep (half `asinh` and kin computed in half, `pow(half, int)` typed in half, `step(edge, NaN)`,
  signed zeros of `round`, `sign`, `max`) are separate gaps.

## [[threadgroups_per_grid]] is the dispatchThreadgroups count, not grid size / threads per threadgroup (#405)

mslc lowers `[[threadgroups_per_grid]]` to Vulkan's `NumWorkGroups`, the group count of the
dispatch. Metal's value is the same for `dispatchThreadgroups`. For `dispatchThreads` Metal derives it
as `ceil(grid size / threads per threadgroup)`. Vulkan only has the group count the host passed to
`vkCmdDispatch`, so the two agree when the runtime dispatches exactly that many groups, and differ if it
dispatches more for a non-uniform grid. diffcheck dispatches
the same group count on both sides, so it cannot catch this.

## [[sample_id]] needs the sampleRateShading feature and is not value-checked (#406)

`[[sample_id]]` lowers to `BuiltIn SampleId`, which declares the `SampleRateShading` capability (the
same one `[[sample_perspective]]` varyings already declared; both now share one `OpCapability`). A Vulkan
device must enable the `sampleRateShading` feature when creating the device, and the pipeline needs
`sampleShadingEnable` for the fragment to run per sample. diffcheck's graphics pairs do not cover
multisampling, so the sample index itself has only been checked by Apple accepting and rejecting the
same sources, not by produced values.

## Scoped enums (enum class): enumerators are not constant expressions for the parser (#407)

`enum class E : int { A, B }` lowers with the unscoped-enum machinery: enumerators are folded to
integer literals tagged with the enum, reached only as `E::A` (also through a typedef), and a value
converts to nothing without a cast. The parser's own constant evaluator (array lengths, attribute
indices, another enumerator's initialiser) does not read a scoped enumerator, even under
`static_cast<int>`, which Apple accepts:

- `float a[static_cast<int>(E::B)]` and `[[buffer(static_cast<int>(E::B))]]` are refused with "not an integer constant expression".
- Inside the enum body an enumerator cannot be named bare (`enum class E { A = 1, B = static_cast<int>(A) + 1 }`).
- Only integer underlying types are taken, and only on a scoped enum; an unscoped enum still cannot name one.

## if constexpr (#431)

`if constexpr (cond)` needs a constant condition (a local variable or a builtin is refused, as Apple does). In a
function template instance, a member function of a class template instance and a member function template, the
branch not taken is skipped unread, so it can name what only the other branch can (the last step of a recursion).
Outside a template both branches are read and checked, and lowered as a plain `if`.

Still refused after this: a class template that recurses through an explicit specialization from a member
function template (`Pow<N>::eval` calling `Pow<N-1>::eval`, ended by `template <> struct Pow<0>`; the shader corpus
file `templates.metal`). The instance is named while the class template is still being read, so it cannot be made
there; see "Class template specializations" above (#416).

## Default arguments (#460)

A helper, a function template or a member function takes a default for a trailing parameter (a later declaration
of a prototype inherits it; an explicit specialization takes the primary's). The default is read where it is
declared and copied into each call (to a copy of it, so one emission never changes another), with its names looked up at
file scope. A default whose name is not declared by then, or that is on an explicit specialization, is accepted where
Apple refuses. A default on a pointer, array, texture, sampler or non-const
reference parameter and on an entry point's parameter is refused. Declarations of one helper share their defaults
(a later one may add a default to an earlier parameter or a prototype's; repeating one is refused, as Apple does),
and calls above the declaration that added a default (including calls inside another default argument) do not see it,
matching Apple.

## Class template specializations, alias templates and member types: what is not lowered (#416)

Specializations are matched by exact arguments (explicit) or by concrete arguments plus parameters standing alone
(partial: `W<T, 4>`, `W<int, N>`); a pattern built from a parameter (`W<T*>`, `W<Box<T>>`, `W<T, N + 1>`) is
refused, as is a default argument in an explicit specialization (spell every argument) or an alias template. An
instance a function template names is made where that function template ends, so a specialization declared
after it is refused ("declared after an instance of it was made"), where clang would still use it. A typedef,
using or enum member of a struct is found by its bare name in the struct's fields, member functions and member function templates (their default template arguments too), but `typedef V Self;` naming a class template's own instance is refused. A class template that calls a member function of a specialization, or recurses through one (`F<N-1>` with a terminating
`template <> struct F<0>`), is wrongly refused with "F<0>::v is called before it is declared", because member functions are
ordered by where their template is defined. An alias template used as a qualifier (`A<float>::v()`, `X<half>::Inner::v()`)
fails with "not a namespace", and `typename X<..>::Type b = ...;` or `typename X<..>::Type(...)` as a statement in a body
does not parse. An alias template that names itself, or a chain of them, stops at a depth of 64. Non-type
arguments are compared as written, not converted to the parameter's type (`V<float, -1>` is not `V<float, 4294967295u>`), and a specialization whose arguments are or contain `char` or `signed char` at any depth (`S<W<signed char>>`) is refused because mslc has one type for both.

## Vexing parse: unused function-looking declarations are rejected, `v(1.0)` calls are not modelled (#356)

`float3 v(float(a));` declares a function in C++ and in Apple's compiler, so a later `v.x` or
`v = ...` is an error there. mslc used to build a variable and accept the use. It now refuses the
declaration itself when every comma group inside the parentheses is `type(name)` or `type()` with a
name (`T v(U(x))`, `T v(U(x), V(y))`, `S s(S(a))`, with `thread` or `const`): "the most vexing
parse". Trade-off, a decision recorded for the owner to override:

- Apple accepts such a declaration when `v` is never used as a value, or is called as a function
  (`float3 v(float(a)); ... v(1.0)`), or tested in a bool context (`if (v)`, `bool v(bool(a)); o[0] = v ? 1 : 0;`,
  through function-to-pointer conversion). mslc refuses all of them, because it lowers no block-scope
  function declarations. A shader that relies on that is declaring an unused function by mistake.
- Empty parentheses (`float3 v();`) are not matched by this check; they still reach the "has no
  arguments" refusal, which Apple does not make for an unused declaration.
- `for (float3 v(float(a)); ...)` is refused by the for initialiser, as any parenthesised
  initialiser there already was. `for (auto v(float(a)); ...)` is refused as a function declaration;
  `for (auto v(a); ...)` is a variable, in mslc as in Apple.

## Apple fuses a * b + c inside one expression; mslc emits a separate multiply and add (#368)

**Status:** open, deliberate. Found 2026-11-15 while fixing #368.

mslc decorates `OpFMul`/`OpFAdd`/`OpFSub` and the float conversions `NoContraction`, which
forbids a driver from fusing `a * b + c` into an fma. Apple's compiler does fuse within one
expression (`llvm.fmuladd`) even in safe math mode, so a result under cancellation can differ by
a ULP or more. mslc matches the strict IEEE result, which is the only one that is the same on
every Vulkan driver; matching Apple would need an explicit `OpExtInst Fma` at each `a * b + c`
the front end can see (not across statements, where Apple does not fuse). `tools/diffcheck`
compiles the Apple side with `contract(off)` to compare like with like. Not scheduled: no
corpus kernel depends on the last bit.

Also tracked in #371:

- `SignedZeroInfNanPreserve` execution modes require `shaderSignedZeroInfNanPreserveFloat32`
  (VUID 06294) on every module and, when any code declares `half`,
  `shaderSignedZeroInfNanPreserveFloat16` (VUID 06293; mode 16 is module-wide). Consumer side in
  indium (`src/indium/device.cpp` and `src/indium/library.cpp`, tested in
  `test/mslc-reflection/mslc-reflection-test.cpp`): `initGlobalDeviceList()` filters out physical
  devices without 32-bit `shaderSignedZeroInfNanPreserveFloat32`, and `PrivateLibrary` checks
  `spirvDeclaresFloat16()` and refuses modules declaring `OpCapability Float16` on devices without
  `shaderSignedZeroInfNanPreserveFloat16`.

Float operations beyond add/sub/mul (#371), measured with `xcrun metal -fno-fast-math -S
-emit-llvm` (safe math; Apple's default is fast math, where every op below is `fast`). Rule: an
operation is decorated when Apple's safe AIR shows a plain op or call, and left alone when Apple
itself emits `llvm.fmuladd` or the op is exact. `a * b + c` is also `fmuladd` in Apple, so the
#368 decoration on add/mul is deliberately stricter than Apple (see above). Revisiting that
conservative choice is a separate decision from this table.
Open gap: Apple's `length`/`normalize`/`distance` rescale by powers of two before squaring, so
`length(float4(1e30))` is finite there, while a GLSL `Length` that squares first can return inf.


| Operation | Apple AIR | mslc |
|---|---|---|
| `/` | `fdiv`, no flags | `OpFDiv` NoContraction |
| `fmod` | `air.fmod` call, no flags | `OpFRem` NoContraction |
| `dot`, `vector * matrix` | `air.dot` per column | `OpDot`, `OpVectorTimesMatrix` NoContraction |
| `matrix * scalar` | `fmul`, no flags | `OpMatrixTimesScalar` NoContraction |
| `vector * scalar` | `fmul`, no flags | `OpFMul` on a splat, already decorated |
| unary `-` | `fneg`, exact | not decorated: nothing to contract |
| `matrix * vector`, `matrix * matrix` | `llvm.fmuladd` | not decorated: Apple allows fusing |
| `smoothstep` | inlined: `fdiv`, `fmul`, `llvm.fmuladd` | ext inst, not decorated: Apple fuses inside it |
| `mix` | opaque `air.mix` call | ext inst, not decorated |
| `length`, `normalize`, `distance` | inlined: `air.dot` + `air.sqrt`/`rsqrt` with power-of-two rescaling for range | GLSL.std.450 ext insts, not decorated; open gap (above) |

## Half divide is not correctly rounded on Apple or lavapipe (#389)

MSL Specification section 8.4 Table 8.3 (p373) states that half-precision `x / y` and `1.0 / x`
are correctly rounded, but neither Apple's GPU nor lavapipe (plain `OpFDiv`) is: for `a = 0x397b`
divided by `3.0h`, the exact quotient is `1870.667` ULP (`0x334f` rounded to nearest-even), while
Apple returns `0x334e` and lavapipe returns `0x3350` (2 ULP apart). Because neither backend is an
exact oracle for half division, `tools/diffcheck/compare.py` applies `HALF_DIVIDE_ULP = 2` to
`half` leaves of a source that names `half` and `/`, while keeping `float` leaves in the same
kernel bit-exact.

## lavapipe cannot execute any mslc module on this machine (RESOLVED, stale)

**Status:** resolved/stale as of 2026-10-13; kept for history, not current guidance.
Originally found 2026-10-10 while verifying #181.

This entry claimed every mslc-produced compute module failed at
`vkCreateComputePipelines` with `VK_ERROR_FEATURE_NOT_PRESENT`, or segfaulted
inside the driver. That is no longer true on this machine: fragment and
compute/kernel lavapipe readbacks have since run cleanly and produced correct,
mutation-sensitive numeric results for #184 (point_size), #220 (texture3d),
#221 (texture2d_array), and #173 (half fwidth), across several sessions
between 2026-10-10 and 2026-10-13. Whatever the original environment fault
was (driver update, ICD reinstall, or a transient local misconfiguration on
this shared machine, never isolated), it no longer reproduces. Left here
rather than deleted so a future reader who hits a *new* lavapipe failure has
the original evidence and knows this specific failure mode was already seen
and later resolved, not to be treated as still-current advice to skip
readbacks on this host.

Original evidence (2026-10-10):

- The device was found, reported Vulkan API 1.4.354, exposed `dynamicRendering`,
  `maintenance4` and `VK_KHR_synchronization2`, and created instance, device,
  queue, buffer, memory and descriptor set without complaint.
- `spirv-val --target-env vulkan1.3` accepted the same modules.
- It reproduced with `tests/compute_buffer_clear.metal` and with a four-line
  kernel that only stores a literal, so it was not a specific feature mslc
  emitted.
- `lldb` put the fault in `libvulkan_lvp.dylib`'s worker thread
  (`___lldb_unnamed_symbol14182 + 356`), with no mslc or harness frame below it.
- It was unaffected by `spirv-opt --freeze-spec-const`, so
  `OpExecutionModeId ... LocalSizeId` spec constants were not the cause.

**Do** attempt a lavapipe readback on this machine; it works as of 2026-10-13.
If a *new* failure reproduces, record fresh evidence rather than reviving this
entry, since the original cause was never identified.

## Framebuffer fetch ([[color(n)]] input) limits (#118)

mslc lowers a fragment `[[color(n)]]` parameter or stage-in field to a SubpassData input
attachment, verified by differential execution in `tests/diffcheck/graphics/framebuffer_fetch.metal`.
What it does not cover:

- The image is always single-sample (MS 0). A consumer with a multisampled colour attachment
  gets an invalid pipeline, where Metal's fetch reads per sample.
- Same-subpass programmable blending, where the fragment reads the attachment it writes, needs
  a GENERAL feedback-loop layout and rasterization-order attachment access when primitives
  overlap within a single draw. The module is the same; the consumer (indium, and `vkhost` in
  `tools/diffcheck`) binds the colour attachments as `VK_IMAGE_LAYOUT_GENERAL` input attachments
  in a render-pass subpass with a self-dependency, and `diffcheck` requires `instances == 1` so
  primitives do not overlap within one draw.
- `float`, `float2`, `float3`, `short4` and `[[color(n)]]` combined with another attribute
  (`[[color(0), flat]]`) are refused as policy: Apple accepts some of them, so these are not
  Apple's rules.
- A mismatched input and output type at one index is refused with Apple's wording, but only
  against the return type of the same function.

## Dual-source blending ([[index(n)]]) limits (#498)

mslc lowers `[[color(0), index(1)]]` on a fragment output field to `Location 0` plus `Index 1`, and
follows Apple's rules (metalfe-32023.864): the index is 0 or 1, needs `[[color]]`, is non-zero only
on `color(0)`, the two sources of a colour have one type, and a fetched `[[color(0)]]` input is
compared with the output at either source. Like Apple, the last two skip a field gated by
`[[function_constant(name)]]`. What it does not cover:

- The values are checked by a scratch read-back on lavapipe (`SRC1_COLOR` and `SRC1_ALPHA` factors,
  with negative controls), not by `tools/diffcheck`, whose hosts set no blend state. Nothing in the
  suite runs a dual-source pipeline, and no module was compared against Metal on a GPU.
- A consumer has to enable `dualSrcBlend` and pick the `SRC1` factors itself. The reflection JSON
  lists bindings only, so it does not say that an entry point writes a second source.
- The checks on the attribute run where a field is parsed. A class template nobody instantiates is
  not parsed, so `template <typename T> struct S { T a [[index(1)]]; };` is accepted where Apple
  reports `attribute 'index' requires attribute 'color'`.
- Apple's wording is kept for the attribute errors, except that Apple prints `'color(1)'` for any
  non-zero colour (`[[color(7), index(1)]]` included) and mslc prints the colour that was written.
  A pair of different types and a duplicated pair are refused in mslc's own words; Apple reports
  `invalid return type 'Out' for fragment function` with a note per field.
- `[[index(n)]]` on a parameter is refused as `unsupported attribute "index"`, where Apple says
  `'index' attribute only applies to non-static data members`.
- Refused although Apple accepts them, none of them specific to the index: an interpolation
  attribute or `[[attribute(n)]]` on a colour output (`[[color(0), index(1), flat]]`),
  `[[raster_order_group(n)]]`, a colour output inside a nested struct, and an attribute list before
  the field's type.
- Also refused although Apple accepts them, and already so before `[[index(n)]]` was lowered: a
  fragment parameter of a struct type whose fields carry `[[color(n)]]` and that has no
  `[[stage_in]]` (`fragment Out f(In i)`), for which mslc reports the misleading `pointer parameter
  needs an explicit address space`; `[[id(n)]]` or `[[user(name)]]` alone on a field of the
  returned struct; and a struct declared with the `class` keyword. A `float`, `float2` or `float3`
  colour input is the #118 policy above.
- Accepted although Apple refuses them at the declaration, in a struct no stage uses:
  `[[color(8)]]`, a `bool4` colour field, and an array member with a colour attribute after its
  bounds (`float4 a[2] [[color(1), index(0)]];`, Apple: `'color' attribute cannot be applied to
  types`). A fragment function that returns such a struct is refused.
- A source gated by `[[function_constant(name)]]` is declared whatever the constant is, as any
  gated colour output is; its values were not read back. Two fields of one colour and one index
  are refused even when a function constant gates one of them
  (`float4 a [[color(0)]]; float4 b [[color(0), function_constant(c)]];`), which Apple accepts.
  That holds without `[[index(n)]]` too.

## half `fwidth` narrows each derivative to half before the sum (#173)

`fwidth` on a `half`/`half2`/`half3`/`half4` argument widens the operand to
`float32` (core SPIR-V derivatives are 32-bit), takes `OpDPdx` and `OpDPdy`, narrows
each to half, applies `FAbs` and adds in half. Apple's GPU does the same: on
`tests/half_fwidth_wide.metal` (1024 next to 2^-10, |dy| = 1.5) both give 1026,
where a float32 sum narrowed once gives 1025. Measured with tools/diffcheck, Apple
GPU against lavapipe: `half_fwidth`, `half_fwidth_special` (rounding, subnormal, Inf,
NaN, inf - inf, overflow) and `half_fwidth_wide` all match bit for bit, and
`tests/half_fwidth_expected_test.py` checks the values against numpy float16.
Not covered: half varyings interpolated from vertex data, and whether Apple uses a
coarse or fine derivative on other hardware (lavapipe is fine).

## mslc emits Vulkan-valid modules that this lavapipe rejects

`PhysicalStorageBuffer64` addressing with a binding-0 address block is correct
for indium and is validated by `spirv-val`, but a driver may not implement it.
Where a read-back is required for such a module, confirm the driver supports
the addressing model before treating a failure as an mslc defect.

## atomic_compare_exchange_weak_explicit accepts a narrower set than Apple (#249)

mslc lowers the weak form only for the shapes below and refuses the rest with a
diagnostic, so these are documented under-acceptances (valid Metal that mslc
rejects), not miscompiles. `atomic_compare_exchange_strong_explicit` does not
exist in Apple's toolchain and is rejected on purpose.

Expected side (`&expected`): only the address of a plain local scalar of the
atomic's own type (`uint` for `atomic_uint`, `int` for `atomic_int`) is taken.
Not supported: `&e[1]` (array element), `&e.y` (a struct member; a vector
element is an error in Apple too), a `thread` pointer local passed as the
expected argument, a builtin parameter, `&*&e`, and a `memory_order(0)` style
order spelled as anything but `memory_order_relaxed`.

Atomic side: only a device `atomic_uint`/`atomic_int` buffer pointer or element
(`&c[i]`, or the pointer itself), `&local` of a scalar threadgroup atomic, or an
atomic member of a struct (`&c->n`, `&r.lanes[i]`, #429; see the entry below).
Not supported: atomic pointers received as helper parameters, a pointer to a
member kept in a local, a `device atomic_uint&` reference, pointer arithmetic on the
atomic pointer, threadgroup atomic arrays, `atomic<uint>`, and an alias
declared with `using A = atomic_uint` (a `typedef` alias is supported).

## Atomic members of structs (#429)

An `atomic_uint` or `atomic_int` member (or an array of them) of a struct is a plain 4-byte `uint` or `int` in the
laid-out struct, and `atomic_*_explicit(&s.n, ...)`, `&p->n`, `&p[i].n` and `&s.a[j]` take the access chain to it, in a
device buffer or a threadgroup struct. Compared with Apple by value (diffcheck). Matching Apple, a plain read, write
or compound assignment of the member is refused, and so is a copy of a struct that holds an atomic (a local, a
by-value parameter or a return type): Apple deletes its default and copy constructors. Not lowered: a pointer to an
atomic member kept in a local (pointer locals are refused), an atomic member of a `constant` struct (every function on it is refused, a load included), and `atomic_float` (needs a float-atomics extension) and a threadgroup
`atomic_uint*` kernel argument, which `atomics.metal` of the shader corpus needs next.

## Threadgroup memory arguments (#373)

`threadgroup T *p [[threadgroup(n)]]` (or no attribute: the lowest free index) lowers to a Workgroup array
whose length is a specialization constant, and the reflection gets one `ThreadgroupMemory` entry per
argument (`metal_index`, `spec_id`, `element_size`, `param_index`, `name`). The host must set that spec
constant to the element count, `max(1, bytes / element_size)` from the byte length Apple's
`setThreadgroupMemoryLength:atIndex:` would take, when it creates the pipeline. The default is 1 element.
Vulkan fixes the length at pipeline creation and Metal at encode time, so a consumer that changes the
length per dispatch needs a pipeline per length (or a cache keyed by it). `element_size` is Metal's, so
a `float3` element steps 16; a `packed_float3` or `bool` element may take more or fewer bytes in the
Vulkan driver, so a host that checks `maxComputeSharedMemorySize` should do it with some margin.

A `threadgroup atomic_uint*` or `atomic_int*` argument is lowered: the pointer itself and `&p[i]` name an element.
Refused, though Apple accepts it: a reference (`threadgroup T &`), a `void` pointee, passing
the argument to a helper function, and pointer arithmetic on it (`p + 1`, `*(p + 1)`). Apple itself rejects a duplicate index, an index above 30, `[[buffer]]` together with
`[[threadgroup]]`, an array-pointer pointee, and the argument in a vertex or fragment function.

## Implicit buffer indices are the lowest free index (#379)

An attribute-less `device`/`constant` buffer parameter takes the lowest `metal_index` that no
`[[buffer(n)]]` in the parameter list claims and no earlier attribute-less buffer took, as Apple does
(read from `air.location_index`; the same rule in kernel, vertex and fragment functions, with
`[[stage_in]]`, textures and samplers numbered apart). Before, it took its position among the
attribute-less buffers, so `(device float *out [[buffer(0)]], device float *in)` reflected `in` at 0
where Apple binds 1. Only the reflection's `metal_index` changes; the SPIR-V, the `member` and the
descriptors do not, because the buffers' members are numbered by parameter order. A consumer that
bound such buffers by the old `metal_index` placed them where Apple code never reads them. A program
needing an index above 30 is refused, as Apple refuses it.

Checked against Apple by name over `tests/**/*.metal` (a capped sweep that stopped early, through
`tests/probes/types/buffer_implicit_*`; `pp_macro_expansion_bomb_rejected.metal` makes Apple's compiler run
away and is skipped): before the fix the only mismatches were the new `buffer_implicit_*` probes
(8 buffers); after it, none. A byte-compare of reflection and SPIR-V over all `tests/**/*.metal`
against the previous build changed only those probes.

## An anonymous enum's enumerator converts to a named enum (#261)

`typedef enum { TA, TB } Anon; constant Mode km = TB;` (and the same through an
argument, a brace leaf, a conditional or a return) compiles. Apple rejects it:
"cannot initialize a variable of type 'const constant Mode' with an rvalue of
type 'Anon'". `requireEnumValue` lets `"<anonymous>"` through at every target,
because mslc cannot tell an untagged enumerator from the target enum's own one;
closing it needs anonymous-enum identity tracking, which does not exist.
Pinned by `tests/probes/types/enum_element_argument_and_brace_accepted.metal`.

A file-scope enum constant initialised with a conditional
(`constant Mode km = c ? MA : MB;`) is also refused as "not a value that can be
worked out", where Apple accepts it; the folder has no conditional.

## A float cast to an enum in a file-scope constant is refused when it does not fit (#261)

`constant Mode km = (Mode)1e30f;` (also `(Mode)2147483648.0f`, `(Mode)-2.7f`, NaN
and infinities) is refused: the truncated value is outside the enum's range,
which C++ leaves undefined. mslc takes the range as 0 up to INT_MAX (it records
an int underlying type unless an enumerator is past INT_MAX); Apple's enum
without a negative enumerator is unsigned, so the refusal is slightly wider than
Apple's range for values in [2^31, 2^32) and for enums with negative
enumerators. Apple accepts the out-of-range casts and folds them through LLVM's
undefined-behaviour rules to host- and pass-dependent values (`(Mode)9e18f` is
-1, `(Mode)-2.7f` is 0), not a language rule mslc could match. Truncations that
fit (`1.5f`, `-0.5f`, `1e-40f`) fold as Apple does. Pinned by the
`file_scope_constant_enum_cast_float_*` probes.

## An ignored nested scalar initializer element is emitted, then discarded (open)

**Status:** open, found 2026-11-15 while fixing #164. Nothing regressed: master
rejected every excess form.

`float x{{a, b}}` keeps `a` and Apple never evaluates `b`, but it does type-check
it. mslc type-checks it by emitting it and lifting the instructions out, so:

- An element mslc cannot lower as a value is rejected where Apple accepts it:
  `i += 1`, an assignment such as `out[1] = 5.0f` ("cannot be used
  as a value"), a void call `g()`, a bare buffer name `in`, `discard_fragment()`.
  `int x{{in[1], i++}}` leaves `i` unchanged in Apple (now lowered, #461). Pinned by
  `tests/probes/construct/brace_local_scalar_nested_excess_increment.metal`.
- The lift leaves unused OpConstant and OpType declarations, a GLSL.std450
  import, and one unused OpVariable in the call case. A half operation in an
  ignored element adds OpCapability Float16 to a module that does not otherwise
  need it. A helper called only from an ignored element is still emitted as an
  uncalled OpFunction.

## Compound assignment reads its target before the right operand runs (found 2026-11-15, #232)

**Status:** open, pre-existing on master. For `n += (n = 10, 5);` Apple's AIR stores
15 (the right operand runs first, then `n` is read), while mslc loads `n` before the
right operand runs and stores the old `n` plus 5. Master does the same with
`n += g(n)` where `g(thread int &r) { r = 10; return 5; }`. The ordering lives in
`emitAssignment`'s compound-assignment path; the comma operator only opens another way
to reach it. Valid SPIR-V, wrong value, so a fix needs a produced-value read-back.

## Forms Apple accepts that the comma operator and void casts still reject (#232)

**Status:** open, all loud rejections, none a miscompile.

- `c ? f() : g();` with void helpers: `isVoidValued` treats only void casts, commas ending
  in one and conditionals of them as void, not calls.
- `return f();` with `f` void in a void function.
- A comma in a constant context: an array size `[(1, 2)]`, `case (1, 2):`,
  `constant int N = (1, 2);`.
- A comma whose right operand writes, used as a value: `x = (a, b = 3)` and `x = (a, n++)`.
- `(n = 1, s).b` on a struct: rejected with the misleading ".b swizzles a value that is
  not a vector", because `structOf` has no Comma case. Making `structOf` throw is wrong
  (it is called speculatively on any expression), so it needs a real case that returns the
  right operand's struct and lowers the member of a value.
- `(n, t) = 3;` is now rejected as "assigning to a comma expression is not lowered yet"
  (probe `comma_assignment_target_rejected`).

## An overloaded helper's Linkage name depends on the overload set this unit sees (#266)

A helper name with one signature in a unit keeps its plain Linkage name (`scaled`), as
before. A name that has two or more signatures in the unit exports each as
`name(parameter types)`, built from the canonical signature (`mixed(float3)`,
`mixed(float,thread const int&)`). The choice is made per unit, so two units of one link
have to see the same overloads of a name: a library that defines `f(float)` alone exports
`f`, and a caller whose own headers also declare `f(float3)` imports `f(float)`, which
does not meet it. Importing one overload of an overloaded name (declared here, defined in
another unit) is refused for the same reason. Apple's own AIR symbols are Itanium-mangled
for every function, which mslc does not follow.

## A conditional or comma argument that is an lvalue is refused when the call chooses among overloads (#306)

A conditional or comma with a place for an operand (`c ? la : lb`, `c ? la : 2.0f`, `(lw, lv)`) is an
lvalue-like value in Apple and can bind a non-const reference parameter; the overload ranking takes it for a
thread prvalue. Such an argument is refused whenever the call has more than one candidate by arity, qualified
or not (`N::f(c ? la : lb)`, `::f(...)` included). With one candidate it is accepted (by value or through ADL).

## A non-const member function writes its object through a reference "this" (#427)

A member function without `const` takes `this` as a `thread S &` parameter, and the call passes the receiver the way
a non-const reference argument is passed: the variable's own pointer when the receiver is a plain local, and a
temporary copied in before the call and back after it when the receiver is a member or an element (the existing
reference-argument lowering, `referenceArgument`). A `const` member function still takes the object by value.
Compared with Apple by value (diffcheck) for a local, a member, an element with a dynamic index, a call chain
through "this" and a class template instance. What is not lowered:

- A receiver that is a call returning a struct by value (`make().add(1.0f)`) works on a temporary copy (#471). One that
  is a call returning a reference (`(a += b) += c`) is refused, because a reference-returning call returns a copy.
  A member or element of a returned value (`make().inner.add(1.0f)`) is refused too; Apple accepts both.
- A receiver whose expression has a side effect (`a[next(i)].add(1.0f)`) is refused, because the receiver is named
  twice by the lowering; Apple accepts it.
- A non-const member function template (`template <typename T> T g(T)`) is still refused as "is not const".
- A `this`-returning member (`Acc &add(...) { return *this; }`) is refused earlier: a reference return is not lowered.
- The same copy-in and copy-out limits as any reference argument apply (an argument that reads the receiver's root
  through a pointer, or writes it, is refused).

## A const member function's receiver aliases a member reference argument (found 2026-11-15, pre-existing)

`struct S { float a; float b; float m(thread float &x) const { x = 7.0f; return a; } };` and `s.m(s.a)` return 7
in Apple and 1 in mslc: the receiver is passed by value, so it is not the object the reference names.

## Helper parameters in the constant address space: what is taken, what is not (#232 f)

A `constant T &c` or `const constant T &c` helper parameter is read-only memory, so it is passed as the
value. Its argument has to be a place in constant memory (a constant buffer parameter or an element or member
of one, a file-scope constant, a constant reference parameter of the caller) of exactly T, with no
conversion; anything else is a diagnostic (Apple refuses a thread or device argument, a literal and a
converted value too). Not lowered, each a loud refusal: a conditional of two constant lvalues as the argument
(`c ? a : b`; Apple takes it as an lvalue), `constant T *` or `constant T *&` parameters, a `device T &`
parameter (still "does not take yet"), a `constant T &&`, and taking `&c` of the parameter. Overload ranking
treats it as an exact match that binds only a constant-space place; the same call with a by-value overload is
ambiguous, as in Apple. The argument is read once at the call, not bound, so a value read through two
aliasing constant references is the same value (nothing can write constant memory).

## Two reference parameters on overlapping places of one variable are refused (#210)

`f(s.a, s.b)`, `f(w.s.a, w.t.a)` and `f(a[0], a[2])` (different members, or different literal indices at
the first step they differ) are lowered: each place is copied in and out on its own. Still refused, though
Apple accepts them, because a pair of copies cannot reproduce a write seen through the other reference: the
same place twice (`f(s.a, s.a)`, `f(a[1], a[1])`), a member with its own struct (`f(s.a, s)`), and an index
that is not a literal (`f(a[0], a[i])`, even `f(a[i].x, a[i].y)`). Apple refuses a reference to a vector
component, element or matrix column element (`f(v.x)`, `f(v[1])`, `f(m[1][0])`, `float &r = v.y;`); mslc
refuses them too, and binds `const thread float &r = v.y;` to a copy, as Apple does. A vector element that
is reached through a call result, a conditional or a cast is not recognised as one.

## Two names for one object in a call that copies elements in and out (found 2026-11-15, #210)

`thread S &r = s; f(r.a, s.a)` and a helper `h(thread S &p, thread S &q) { return f(p.a, q.a); }` called
as `h(s, s)` pass two copies of storage that is the same object, so a write through one is lost or stale
(Apple: both references alias). Pre-existing; the check sees names, not objects.

## A constant-buffer struct argument never matches a constant reference in an overloaded call (#232 f)

`h(const constant A &)` against `h(const thread A &)` or `h(B)`, called with `ca[0]` of a `constant A *`, is
refused as "no matching function" (the buffer layout type is not the parameter's type), where Apple picks
the first, or `h(B)`. A loud over-rejection.

## Constant references: what is not modelled (#232 f, review follow-up)

A vector component or element of a constant vector chooses among overloads with a `const constant float &`
candidate: Apple finds the candidate viable and errors if it wins, mslc refuses the call. `const device float
&r = b[0].x;` and the constant equivalent are refused (the copy is thread memory; Apple refuses the mismatch).

## Overload sets, using declarations and argument-dependent lookup: what is not followed (#266)

- A using declaration names the overloads declared above it, and a later one is not found
  through it (Apple). mslc refuses a new overload declared after a using declaration of its
  name instead of modelling the cut-off.
- Argument-dependent lookup adds the same-named functions of the namespace of each struct or enum
  argument, found from the argument's type when it is a name, a member, an element, a call result,
  a comma or a conditional whose arms agree (#306; an assignment or a cast to a struct is not lowered as an argument at all, and `enumOf` has no case for an assignment). Not followed: the namespace of
  the pointee of a pointer argument (`g(&s)`; passing `&x` to a helper is refused on its own, so
  nothing valid is lost today), and a friend function defined in a struct (not parsed). The
  enclosing namespace of an inline one, and the inline members of a namespace, are followed. A
  struct the emitter cannot name before evaluating adds nothing.
  The passes that run before emission (the import scan, the reservation of file-scope samplers) read a
  call's names from the source and do not see what lookup adds: a function declared and defined
  elsewhere that only argument-dependent lookup reaches is refused, and a file-scope sampler
  named by a function only it reaches is not counted against its entry point.
  A file-scope sampler a function names, or one it reaches through a call, makes that function
  emitted once per entry point that reaches it (#167); the call from an instance member is
  followed by name, since the receiver's struct is known only when the call is emitted, so a
  same-named member of another struct that names a sampler reserves it too: listed, unused.
  A function that reaches one of those only through argument-dependent lookup is refused.
- A helper no entry point reaches is not checked for a call to an overloaded name (arity, no
  matching function, declared above); resolution happens where the call is emitted.
- Beside other overloads, an element or member of a local that a mutable reference parameter could
  bind is refused unless it is a local name or an element of a local array of scalars (a vector
  component cannot be bound, and Apple errors on it after choosing the reference). A device or
  constant lvalue is classified (it never binds a thread reference).
- An import of an overloaded name is refused, but the plain Linkage name of a function with one
  signature does not tell `f(E)` from `f(int)`: an import of one links to an export of the other.

## String literals, char pointers and pointer-to-bool are rejected on purpose (#156)

Apple's compiler accepts `const constant char *p = "abc"`, `constant char *p = "x"`,
`bool b = "x"`, `if ("x")`, `sizeof("abc")`, `"abc"[1]`, `"a" "b"`, `u8"abc"`, `R"(abc)"`, `L"x"` as a `bool`, in `sizeof` or as a `wchar_t` pointer
(only `const constant char *s = L"x"` is rejected there), `static_assert(1, "msg")`,
and accepts a kernel buffer pointer in a bool context (`bool b = p`, `if (p)`, `!p`; measured
with `xcrun -sdk macosx metal`). mslc rejects all of them, deliberately. The decision is a
rejection with a clear diagnostic ("a string literal is not lowered; mslc has no string type,
so char pointers, char arrays and bool-from-pointer are not lowered"; "a prefixed string
literal ..."; "the buffer ... is used as a value (a comparison, a conversion to bool or a copy); mslc does not lower pointer values yet"), not an accident.

Why: no corpus shader uses a string literal; a char pointer to one has no SPIR-V
representation without a constant char array plus a pointer into it; a pointer in a bool
context would need a null test, and the Logical and PhysicalStorageBuffer addressing mslc
emits give a pointer no meaningful null.

What accepting them would need: a constant char array lowering (a Private or UniformConstant
variable with an initializer), a pointer type for `const constant char *` as a value, array
decay and indexing of a literal, adjacent literal concatenation and `sizeof` folding in the
parser, prefix and raw-string lexing, and an explicit pointer-to-bool rule for buffer
pointers (a constant true, or an address compare against zero in PhysicalStorageBuffer64).
Related and separate: a helper function taking a `constant char *` parameter is refused by
the helper pointer-parameter limit, not by this one.

Also recorded under this entry, all measured against Apple and all pre-existing:

- `static_assert(1, "msg")` inside a function is rejected with the string-literal wording above,
  because mslc has no `static_assert` and reads it as a call with a string argument.
- Raw strings Apple accepts (`R"d(a;b)" c)d"` and a multi-line `R"(...)"`) still fail in the lexer
  with "newline in a string literal at offset N", so the prefixed-literal message never fires
  for them; it fires only for a single-line prefixed literal that the lexer keeps whole.
- Character literals (`'a'`, `u8'a'`, `L'a'`) are not lexed at all ("unexpected character"),
  although Apple accepts them.
- A prefix separated by a space (`L "x"`) is an identifier and a literal, and keeps the
  "expected ; after a declaration" error (Apple rejects it too).
- The buffer-as-value message ("the buffer ... is used as a value") covers every use of a
  kernel buffer pointer as a value: a comparison, a conversion to bool, a copy. Apple accepts
  comparisons and bool tests and rejects `float x = p`; mslc rejects all, with one wording.

## Brace elision: forms Apple accepts that mslc refuses (#161)

Refusals, not miscompiles; each fails with a diagnostic.

- A designator over a struct member with a bare value, `Outer o{.p = 1.0f, .c = 3.0f}`: Apple elides
  under the designator (p.a = 1, p.b = 0); mslc reports "a struct converts to another form of itself only".
- A member with a user constructor, `struct OC { Ctor k; float c; }; OC o{1.0f, 2.0f};`: Apple calls
  `Ctor(float)`; mslc rejects brace initialisation involving declared constructors.
- A member struct with an array member reached by elision is rejected as not lowered (arrays: #131).
- An empty brace initialiser with a deduced length (`float d[]{};`, `float d[] = {};`) is refused ("has no size and needs an
  initialiser list"). Apple accepts it as a zero-length array; mslc has no zero-length array type.
- Other deduced-length brace forms Apple accepts and mslc refuses loudly: brace elision (`float m[][2]{1,2,3,4}`,
  `S w[]{1,2,3,4}`), a deduced array in a for-init (`for (float w[]{1,2};;)`), and `threadgroup float w[]{1,2}`.

## [[fallthrough]] placement: two shapes still differ from Apple (#355)

The placement check follows a marker through nested blocks, `if` branches and nested
switches (see `endsWithFallthrough` in `src/parser.cpp`). Two shapes still differ from
Apple, both the same as before that change:

- A marker before the first case label, inside a loop (`switch (i) { for (...) { [[fallthrough]]; } case 9: ... }`):
  Apple rejects, mslc accepts. Statements in a switch preamble are not checked at all.
- A marker after something that always jumps, but is not a plain `return`/`break`/`continue`
  (`if (c) { return; } else { return; } [[fallthrough]]; x = 1u;`, or `while (true) { ... } [[fallthrough]]; x = 1u;`):
  Apple accepts because the marker is unreachable, mslc rejects. Only a direct `return`,
  `break` or `continue` earlier in the same block makes a marker unreachable here.

Also unchanged from before #355, found by comparing 224 generated switch programs with Apple:

- Shapes where a marker is made unreachable inside a nested block or an `if` and a statement
  follows the block: `case 0: if (c) { break; [[fallthrough]]; } x = 1u;`,
  `return; if (c) { [[fallthrough]]; } x = 1u;`, `return; [[fallthrough]]; if (c) { [[fallthrough]]; }`.
  Apple rejects, mslc accepts.
- `return; switch (y) { case 1: x = 1u; [[fallthrough]]; }` before an outer label (the inner
  switch's marker after a jump): Apple accepts, mslc rejects.

## `using precise::sqrt;` beside `using namespace metal;` is accepted (Apple rejects the call as ambiguous)

`using namespace metal; using precise::sqrt;` followed by a call `sqrt(x)` is rejected by Apple
(`metal::sqrt` and `metal::precise::sqrt` are both visible), but mslc accepts it: the using
declaration records the bare name `sqrt` as the library's, and mslc does not model the library's
overload sets across `metal`, `metal::precise` and `metal::fast`. Only invalid source is accepted
(both spellings lower to the same GLSL `Sqrt`), so no valid program changes value. Found in review
of the #354 fix.

## Constant-expression narrowing: over-accepts and gaps (#160)

Apple rejects these and mslc accepts them. They predate the #160 change (the reviewer found
them on master as well), so neither is a regression.

- `const int k = 3; const thread int& r = k; float x{r};` is accepted; Apple does not treat a
  reference to a const as a constant, so it rejects the narrowing.
- Code after a `return;` (declarations, nested blocks, if bodies, switch cases) is now type-checked as
  Apple does, by lowering it once more in a scratch module that is dropped, so it adds no capability,
  type or constant to the real one (an uninitialized declaration after a `return` in a non-last switch case
  gets storage in the real module only when a later case names it). A function with dead code is therefore compiled twice, and a form
  mslc does not lower yet is now refused in dead code too.
- A live module that uses both `uchar` and `char` (`uchar x{200}; char y{100};`) carries `OpCapability Int8`
  twice (spirv-val accepts it). Predates #160; found in review.


Arithmetic on a scalar bool promotes it to int, in code and in a constant (`float x{true + 1}`, `-flag`,
`i += flag`). Still refused as "not lowered yet": arithmetic or a unary `+ - ~` on a bool vector (Apple
accepts it), and a compound assignment whose target is a bool (`b &= c`, `b += 1`; Apple accepts it).

Forms Apple accepts that the validity proof still leaves as the unsupported-proof diagnostic:
char literals such as `'a'` in a constant (parser limit), a float-to-integer cast inside a vector constructor of a constexpr list
(`constexpr int3 v{int3(1.5f)}`), and a file-scope `constant` initialised with a float division by
zero that is then narrowed to half. A file-scope `constant int g = true ? 1 : 5 / 0;` (an unchosen arm that
does not fold, outside a function) is refused with "not known outside a function"; Apple accepts it.
A condition that is a constant but not provable (`constant float c = 1.0f / 0.0f; char z{c ? 1 : 300};`) is
refused as an unsupported proof; Apple accepts it.

## Nested field designators are rejected by the parser (#163)

Apple accepts `O o{.p.a = 1.0f, .c = 2.0f};` (a designator that names a member of a
member). mslc stops in the parser with "expected = after a field name". This is a
separate parser limit; the duplicate and reordered single-level designators of #163 are
supported. Dropped or type-probed initialisers no longer leave dead function locals.

## S{...} temporary forms still refused (#251)

Apple accepts the first five, which are refused loudly. It also rejects the last two, so for those only the wording differs.

- `using T = S; T{1,2}`: an alias of a struct, scalar, vector, pointer (`using P = device float*;`) or array
  (`using A = float[4];`) works at file scope and in a function (it ends with its block). Still refused where Apple
  accepts: an attribute (`using T [[maybe_unused]] = S;`), a function
  alias that hides another declaration of its name, a `const` or address space written beside a pointer alias
  (`const P p`), a pointer or array of an array alias (`A x[2]`, `A*`), and an array alias as a struct member or a
  helper parameter (as `float a[4]` there). A local of a pointer alias is the existing "a local pointer" refusal.
  `typedef S T; T{1,2}` works, at statement start too.
- A struct with an array member is brace-initialised with the array in its own braces (`A x{{1,2},3}`, designators
  included). Still refused where Apple accepts: brace elision into the array member (`A x{1,2,3}`),
  indexing a temporary (`S{{1,2},3}.a[1]`), and the
  parenthesised copy `A z(A{{1},2})` ("constructing a A is not lowered yet", as for any struct).
- File-scope `constant` structs now take an ordered list (`constant P g = {1, 4};`, `P{...}`, nested and arrays of structs,
  a list that stops early zero-fills). Still refused where Apple accepts: an array member (`constant Q g = {{1,2,3},4};`
  gives "a constant of \"\" is not a struct this source declares"), and reading a nested struct field of a non-array struct
  constant (`g.n.x` gives "\"g\" is not a parameter or local"; `g[i].n.x` on an array works). Designators out of
  declaration order (`{.b = 2, .a = 1}`) are refused.
  Also refused where Apple accepts: brace elision (`struct S{In n; int b;}; S g = {1.0f, 2, 3};` reports a misleading
  "3 values, and it has 2 fields"), a designator that re-targets an earlier field (`{1.0f, .a = 2}`, now "field a is not at
  position 1"), and a struct whose member is an array of structs (`{{{1.0f,2},{3.0f,4}}}`, "a float constant takes one value
  in a brace list, found 2"; the array-member path is the same one as above and predates #485).
- A file-scope `constant` of a scalar, vector or array takes its brace list with or without "=" (#390); a vector's
  brace list still requires all of its components (an empty or partial list such as `constant int4 z{};` or
  `constant int4 v{1, 2};` is refused, where a scalar or array zero-fills). A bool
  still does not convert to or from a number in a constant, where Apple accepts both: `constant bool b = 1;`,
  `constant bool b{1};`, `constant int k = true;` and `constant float f{true};` are refused.
- Assigning to a conditional or comma that yields a place, including `(c ? s : t) = S{3,4}`,
  `(c ? S{1,2} : S{3,4}) = S{3,4}`, `(c ? s : t).a = 9` and a reference bound to a member of one;
  a store, `++`, reference binding or by-reference argument on such a member is refused with a
  message that names the conditional or comma. A member of a conditional with an indexed array,
  read as `(c ? s : t).arr[1]`, says "a member or an index has to start at a name mslc knows".
- `(&S{1,2})->a`: Apple rejects it too ("taking the address of a temporary object", an error); mslc
  says `&` is not supported.
- `S{1,2} += S{1,2}`: Apple rejects it too and names the operator ("no viable overloaded '+='");
  mslc says "no viable overloaded compound assignment" for a S temporary.

## A function or variable named like a struct or enum: forms still refused or not hidden (#348)

A function or variable of the same name now hides the struct or enum tag before `(` and `{`, and
in a declaration, as in Apple, so the silent wrong-callee cases are gone. Still different:

- A function template named like a struct (`#348` says "or function template, see #341"): rejected
  loudly by the #341 diagnostic ("the function template S shares its name with a type"); it is
  tracked under #341.
- A local or block-scope struct beside an outer function of the same name (`struct S{..}; S s;`),
  `struct n::S s(..)` beside a variable `n::S`, `struct S s(..)` inside a namespace, `sizeof(struct
  S)` beside a function `S`, and a typedef'd struct construction `typedef struct S T; T(1.0f)`:
  Apple accepts them, mslc refuses them loudly (identical on master).
- `(S)x`, a C-style cast to an enum `S` that a function or variable hides: mslc accepts it where
  Apple rejects it; it picks no wrong callee.
- Wording: where Apple says "must use 'struct' tag to refer to type 'S'", mslc says "expected ;
  after an expression statement, found identifier s"; for a variable it says "S is not a builtin
  mslc recognises" where Apple says "called object type float is not a function".
- No probe pins that a function declared AFTER a use leaves the struct visible at the use (the
  behaviour is correct; the guard against hiding by a later declaration is untested).

## Wording gaps on references to members of temporaries (#251)

None of these is a wrong accept, but some are forms Apple accepts that mslc still refuses. Each row was
measured with `xcrun metal` and `mslc` on the same source.

- Refused where Apple accepts, because a matrix `operator[]` gives an lvalue even on a prvalue (`Q` holds a
  `float2x2 m`, `mkm()` returns a `float2x2`, `sw` takes `thread float2&`): `sw(Q{}.m[0])`, `sw(mkq().m[1])`
  and `sw(mkm()[0])`. mslc says "a member or an index has to start at a name mslc knows" for the first two
  and "assigning to an element of a value that is not a local, a struct member or a buffer element" for
  the third. The reference declarations (`thread float2& r = Q{}.m[0];`, `= mkm()[0];`) say "a place mslc
  cannot name", and through a conditional (`(c ? q1 : Q{}).m[0]`, `(c ? m1 : mkm())[0]`) they name the
  conditional, in a declaration and as an argument.
- `thread float& r = (c ? s : S{1,2}).v.x;` and `(c ? S{1,2} : s).v.x`: Apple says it cannot bind a
  temporary; mslc says the reference is bound to a component of a vector.
- `constant int& r = S{1,2}.a;` (y10): Apple says the binding "changes address space"; mslc says "a place
  mslc cannot name". `constant int& r = (c ? s : t).a;` and the `(c ? S{1,2} : t)` form (y31, y11): Apple
  says the same; mslc names the conditional.
- `one((c ? cs[0] : cs[1]).a)` for a `constant` buffer `cs` (x15): Apple says "no matching function" (cannot
  bind a reference in address space 'constant'); mslc names the conditional.
- `two((c ? s : t).a, S{1,2}.b)` (x27): Apple refuses the second argument ("expects an lvalue for 2nd
  argument") and accepts the first; mslc refuses the first, as a member of a conditional.
- `one(ds[0].a)` for a `device` buffer `ds` (x14): Apple says "no matching function" (cannot bind a reference
  in address space 'device'); mslc says the argument is not a variable of this function.

## enable_if defaults and type traits (#341, slice 3)

- Folded, measured against Apple: `is_same`, `is_floating_point`, `is_integral`, `is_arithmetic`, `is_signed`,
  `is_unsigned`, `is_scalar`, `is_vector`, `is_class`, `is_enum`, `is_const` (as `::value` or `_v`) and the types
  `enable_if`, `enable_if_t`, `make_scalar`, `make_scalar_t`. Metal's traits differ from C++'s (a vector is
  floating point, integral, signed or unsigned by its element; a matrix is only a class). Any other `is_*<...>`,
  `is_convertible` included, and a trait of a pointer, array, texture, sampler, atomic or address-space type
  is a diagnostic.
- An unsatisfied `enable_if` in a default, a return type or a parameter drops the template from the call's
  candidates. A condition that names a type parameter still being deduced is assumed satisfied while the
  signature is read for deduction and decided when it is read again with the type.
- Refused: `enable_if` as a non-type parameter's type (`typename enable_if<C, int>::type = 0`), as a
  statement-level local's type (`enable_if_t<C, int> y = 1;`), and a non-type default that reads a type
  parameter (`bool B = is_same<T, float>::value`) where the signature itself needs that constant
  (`enable_if_t<B, int> f(T)`), as it is then evaluated before the type is deduced. Elsewhere such a default is
  evaluated after deduction (#499).
- Not diagnosed (mslc is more lenient than Apple, no wrong value): two templates of one name and signature
  that differ only in their defaults, or a default repeated on a redeclaration (Apple: "template parameter
  redefines default argument"); an `enable_if<false>` or an undeclared trait in a template that is never
  instantiated, and an enable_if whose condition does not name a template parameter and is false
  (`enable_if_t<false, int>`, `is_same_v<float, int>`), which drops the template silently where Apple rejects
  it at the definition.
- `volatile` is not part of a type in mslc, so a trait of a volatile type and a volatile template argument
  (`f<volatile float>`) are diagnostics; Apple treats `volatile float` as a type of its own.
- A trait of a struct declared after the template that uses it, inside a namespace, is "not a type mslc
  knows" (an error, no wrong value).
- A function attribute ahead of a helper's return type is dropped for `always_inline`, `noinline`, `unused` and
  `used` (METAL_FUNC) and refused for any other, on a template when it is instantiated.

## Function template instantiation: what is refused or approximated (#341, slice 2)

Each of these is a diagnostic, not a silent pick, except where it says "approximated".

- A call whose template parameter would be deduced as an address-space-qualified type is refused: a
  reference parameter (`thread T&`, `const thread T&`) given an lvalue in device, constant or threadgroup
  memory makes Apple deduce `T = device float` and bind it, where a function taking `thread float&` cannot
  bind that lvalue. mslc has no qualified `T`. A by-value `T x` is unaffected (T is `float`).
- Partial ordering is not modelled: two templates that rank alike are reported ambiguous even where C++
  prefers the more specialised one.
- The result type of `f(x)` is known only once T is deduced, so `f(s).field` on a struct result is refused
  (it reads as a swizzle), and an unqualified call whose argument is such a call and whose name a function in
  a namespace shares is refused (argument-dependent lookup would need the struct). Assign the result to a
  variable first.
- Approximated: a `packed_float3` argument deduces `T = float3` (Apple deduces `packed_float3`). The two
  differ only in storage layout, so the instance computes the same values; mslc cannot tell them apart
  anywhere else either.
- Deduction from an enum, from a pointer that is not a local array, and from a texture is refused.
- Not lowered: `vec<T, N>` and other template-id types in a signature, `typename T::type`, trailing return
  types, default function arguments, enum-typed non-type parameters.
- A constant used in a function body above its declaration (`float g() { return K; } constant float K = 5.0f;`)
  is accepted for a plain helper and for an instance, where Apple reports an undeclared identifier. This is
  older than templates (the file-scope constants a function sees are not limited to the ones above it).
- Inside an instance, a call whose arguments name a parameter of the instance's template type is looked up
  through its struct arguments' namespaces at the end of the file (clang's point of instantiation). A call
  whose arguments do not (a local, a literal) is bound where the template is declared in Apple; when a
  function it could take is declared below the template, mslc refuses it. A local that has a dependent type
  (`T y = x; g(y)`) is treated as not dependent, so that case is refused too when such a function exists.
- An instance is an internal function: a `--compile-library` unit never exports or imports it (Apple makes it
  `linkonce_odr`), and an instance that calls a function the unit only declares is refused.
- A helper reached only through an instance that names a file-scope sampler is not reserved that sampler (the
  scan follows calls by name), so the sampler is unbound and the compile fails with `"smp" is not a sampler`.
  Pass the sampler as an argument. An instance that names one itself is refused earlier, with the same advice.
- Older gap, refused and not miscompiled: `f(sa, 1)` where `::f` takes one argument and `A::f(SA, int)` is found
  through the struct argument's namespace is refused by validateHelpers' by-name arity check before lookup
  runs ("call to f passes 2 arguments, and it takes 1"); Apple calls `A::f`.
- A float literal is parsed to a double and then rounded to float, so a literal just above a float
  neighbour double-rounds: `1.0000000596046448` gives mslc 1.0 where Apple gives 0x3F800001. Seen in
  braced, scalar and function-body positions, and the same on master. Parsing the literal text
  directly to float (as `strtof`) would fix it.
- `const volatile int N = 3; float a[N];` as a local: Apple refuses it ("array size is not a
  constant expression"); mslc accepts it, because the parser does not record `volatile` on a type.
  The length it takes is the right one, so this accepts invalid source and miscompiles nothing.


## Class template instantiation: what is refused or approximated (#341, slice 5)

A `template <...> struct S { ... };` is kept as tokens and re-read, with its arguments bound, the first time
`S<args>` is named; the instance is an ordinary struct called `S<args>` with its member functions and
constructor as helpers. Checked against Apple by execution on about 900 of 2,100 generated programs that both compilers accept
(member and free-function choice, non-type and default arguments, nested instances, buffer layout and `sizeof`):
no value differed in those, but two shapes found by review differed and are now refused (a using declaration
below the template that rebinds a name, and a later overload found by argument-dependent lookup).

- Refused, with a diagnostic naming the template and the arguments: partial and explicit specialisation,
  `class` and `union` templates, a base list, a forward declaration, static data members (also refused in a
  plain struct), overloaded constructors (also refused in a plain struct),
  instantiation deeper than 64 (Apple: 1024), and any error inside the instance.
- An instance first named inside a function template or a member function template (`Box<T> b;` with T the
  template's parameter, `Box<float>`, `Box<Box<T>>`, `Vn<float, N>`) works (slice 5d). The throwaway parser that
  reads a function template's instance cannot declare a struct, so it asks for the instance and the file is
  parsed again with it made where its class template and argument types are first declared (one more parse per
  distinct instance, at most 64: more is refused). Refused: an argument type declared after the function template;
  a file-scope name the class template spells that is declared
  anywhere after it (a loud false refusal when it is unrelated); and a using declaration or directive after the
  class template in a scope it reads from, checked at the end of the file. Explicit instantiation of an entry point
  (`template [[host_name("kf")]] kernel void k<float>(...)`, vertex and fragment included) is lowered (#341);
  omitting `[[host_name("...")]]` on an explicit entry-point instantiation, `[[host_name("...")]]` on a helper
  or non-template entry point, conflicting parameter attributes on the instantiation, and a `host_name` that
  collides with a helper function name remain refused (Apple accepts omitting `host_name` when unique, accepts
  `host_name` sharing a name with a helper, and ignores conflicting attributes on named instantiation parameters).
- A deduced instance in a function template's signature (`T unbox(Box<T>)`, `Box<Box<T>>`, `Pair<A, int>`, `Box<T>
  make(T)`) works (slice 5e): the instance is a marker type while T is being deduced, and an argument that is an
  instance of the same class template gives T its argument (one T named twice must agree, also with a plain `T x`).
  Refused: `Box<T>*` or an array of instances as a parameter; a constant parameter deduced through an instance
  (`Vn<T, N>`, which Apple accepts); an instance that leaves an argument to its default while a parameter is still
  to be deduced (`D<T>` for `D<T, U = int>`); an instance over a deduced parameter in a return type used as
  `make(x).field` (`f(x).field` is refused for every template). `f(Box<T>)` beside `f(T)` is an ambiguity here and
  Apple picks the first by partial ordering (not modelled).
- Every member function of an instance is read when the instance is made, so an unused member whose body does
  not compile for that argument is an error here and not in Apple. Apple reads a member only when it is used.
- Member functions count as declared where the template is. Clang instantiates at the end of the file, where an
  unqualified call in a member finds by argument-dependent lookup what is declared below the template, and which
  argument types reach the call is not modelled. So an instance is refused, at the end of the file, when the
  template makes an unqualified non-member call of a name that has a function above the template and anything of
  that name (a function, a function template or a using declaration, in any namespace) is declared below it. It
  over-approximates: an unrelated `Z::h(int)` below the template also refuses (a loud false refusal), and so does
  a late `g(float)` where Apple binds an earlier `g(int)` for a scalar. Declare every overload above the template.
  A using declaration of a name the template spells, or any using directive not naming the template's own
  namespaces, made after it in a scope it reads from (including namespaces those nominate, transitively) is
  refused. A late `using` that Apple would not let change the result (a same-namespace `using X::K;` below a
  template reading K, `using metal::precise::sqrt;`) is refused too: false refusals.
- A name an instance reads (typedef, constant, struct, default argument) that is declared after the template is
  refused ("is declared after the class template that uses it"): clang reads it from the definition, so using
  the later one would change the value (a shadowing `N::K`) and Apple rejects the plain case.
- Nested instances keep the order of their own template (#383): a member of `In<T>` read while `Out<T>` is made
  binds what was declared above `In`, not above `Out`. A namespace the template names in a qualified call
  (`N::h(v)`) counts as a scope it reads from, so a using declaration or directive made in it below the template
  is refused (Apple keeps the earlier `N::h`; a false refusal where the later one would not be picked).
  A namespace alias named in the template (`A::h(v)`, `namespace A = N;`, also an alias of an alias or of a nested
  namespace) counts as its target (#385). Which alias a qualified, directive-reached or inline-namespace spelling
  means is not resolved: every alias that exists at the definition under a name the template mentions counts, so
  the same late using in its target is refused. That over-refuses a same-named alias in an unrelated namespace
  (`namespace Q { namespace A = N; }` while a real `A::h` is called; Apple gives the earlier value), and a late
  using directive there, where Apple also gives the earlier value.
- False refusals: `A<(8>>1)>` (a `>>` inside parentheses in an argument), a using directive that makes a member's
  constant look ambiguous where Apple binds the file-scope one, and `BH::f()` through a typedef of an instance.
- The restore of a parameter binding that was absent before an instance (erase afterwards) cannot be observed
  from source: the block that names it is gone, so no probe pins it.
- An unused template is accepted without being read, so an undeclared type in its body is accepted where
  Apple reports `unknown type name`.
- `S<args>` as written is canonicalised: `S<float>` and `S<F>` for `typedef float F` are one struct, `S<const
  float>` another; a struct argument's namespace is spelled `$` in the instance's name (never shown).
- Older gap (master, not templates): calling a non-device member function on a `device const` object is accepted
  where Apple rejects it.

## Member function templates: what is refused or approximated (#341, slice 5c)

`template <...> R f(...) const {...}` in a struct or in a class template is read once per call with its arguments, as
a function template whose first parameter is the object (`this`). Checked against Apple by execution: 591 generated
programs that both compilers accept (of 780; the rest are refused by both compilers or by mslc for a reason listed here)
and 26 hand-written ones, covering deduction from values, references, vectors, structs and local arrays, explicit
and default arguments, non-type parameters, overload sets by arity, mutable references, a template calling other
members and templates, helpers, function template instances, namespaces, a call result or a conditional as the
receiver, and `Box<T>` members: no value differed.

- Refused, loudly: a member template beside a member function of the same name (Apple takes one overload set), a
  static member template called through an object (`s.f(x)`; Apple takes it, call it as `S::f(x)`), a static and a
  non-static member template of one name, `explicit`, `virtual` and `friend`, a non-const one (as every non-const
  member), an explicit specialisation or instantiation, an out-of-line definition (refused where it is written), a
  template parameter named like one of the class template's, a member template of an unnamed struct, and a call on
  an object in device, constant or threadgroup memory (Apple rejects that too).
- The static and non-static member template check depends on declaration order (#341): a non-static member
  function declared after a static template of its name is accepted, and the reverse order is refused. Apple
  accepts both orders.
- `template <typename U> U static f(U x)` (`static` after the return type) is refused with a misleading "is not const"
  message, because only a leading `static` is read; Apple accepts it (#341).
- The result type of `v.f(x)` is known only once the arguments are deduced, so `v.f(x).field` is refused when the
  template returns its own parameter (it reads as a swizzle), as for a function template. A result that does not
  name a template parameter (`P f(U) const`) is a struct value as usual.
- An instance of another class template that names the member template's parameter (`Box<U>` inside it) works (slice 5d, see above).
- Overload resolution among member templates is the function templates': partial ordering is not modelled, so
  `f(U, U)` beside `f(U, int)` called with two ints is reported ambiguous where Apple prefers the second.
- A member template of a class template instance is subject to the class template's late-declaration rules (see
  above), so a function or constant declared below the class template that its body names is refused.
- `v.f<float>(x)` is read as template arguments only when some struct declares a member template `f` and a `>(` closes
  the list; a comparison written that way is left alone.
- Inside a template, `x.f<float>(a)` without the `template` keyword is taken only when `x` is `this`, a local or parameter
  whose declared type names no template parameter (and no `auto`, no local), a field of `this` of a non-template struct, a
  field or element of such a receiver, the result of a plain (non-template) function called with literals or such
  receivers, or `auto a = B{...}` with `B` a plain struct. A block-scope using-declared type counts as concrete. Inside
  a class template the receiver may be a concrete local (a `W<float>` local and a `W w = *this;` local of the injected name are concrete, as the member belongs to the current instantiation; a field of the injected-name local, or of one of its elements, is dependent), never a parameter, a field
  or a call: those are refused loudly and ask for `.template`, as class-scope typedefs are not tracked. Other
  concrete receivers Apple accepts (a call result of a function with other arguments, `B{...}.f<float>()`, an
  element indexed by an expression such as `loc[int(x)]`) are also refused loudly. An element needs a literal or independent index,
  as Apple treats `loc[x]` with a dependent `x` as dependent.
  A `W<T> w = *this;` local inside the class template `W` is the current instantiation too and Apple takes `w.f<float>(x)`
  bare; mslc refuses it loudly and asks for `.template`.
  `x.template f(a)` (deduced arguments) is accepted when some struct declares a member template `f`; Apple rejects it when `x`'s own `f`
  is a plain member, which mslc diagnoses at the call. No wrong value comes of any of these.
- A program-scope receiver (a `constant` object) is not reached: mslc refuses its `constant`-qualified member
  template at the declaration ("the declarator of the template "f" is not a shape mslc can name the function in");
  Apple accepts it. Reproduced with att/e01 in review of #386.
- `x.f < 3 > (y)` on an int field, where some struct declares a member template `f`, is refused with the misleading
  "not a texture parameter" message; Apple accepts it as a comparison. This also fails outside templates, so it predates
  #386.
- The class-instance flag set in `parseInstance` (`_classMemberInstance`) has no probe pinning it, and its purpose is
  not reachable today.
- A member template that is never called is read at no point, so an error in its body is not reported (Apple reports
  only the non-dependent ones).
- Older gap, unchanged: a non-template member function called on a device object is accepted.
- `mk().f(x)` and `(c ? a : b).f(x)` evaluate the receiver once, as a member function does.

## Library namespace lookup: leftovers found while fixing #344, #345 and #357

All of these predate those fixes; counts are from generated differentials against Apple.

- A user namespace `precise` or `fast` (at file scope, or inside `A` with `using namespace A;`) beside
  `using namespace metal;` is silently bound, where Apple reports the name ambiguous with
  `metal::precise` or `metal::fast`. This is the mechanism #345 fixed for `metal` itself, not yet applied
  to the library's sub-namespaces (about 29 cases).
- Unqualified `abs` or `sqrt` with no directive for `metal` in scope is accepted, where Apple reports an
  undeclared identifier (about 34 cases).
- The library's names are visible without `#include <metal_stdlib>` (about 11 cases).
- `namespace NB { typedef int metal; }` followed by `metal::abs` is accepted (2 cases).
- A file-scope vector constant folds only from a braced list or a constructor of its own type
  (#347, #363). Still refused though Apple accepts them: another constant (`constant int4 k = a;`),
  an expression on one (`-int4(1)`), a vector that narrows to a shorter one (`int3(int4(...))`), a
  wider scalar-from-vector mix Apple also takes, `'a'` as a component (parser limit), and a float
  too large for the integer (`int4(2147483648.0f)`, which Apple saturates). Apple rejects, and so
  does mslc, a vector piece of another scalar type beside other arguments (`int4(uint2(1, 2), 3, 4)`).

## sizeof: what is refused (#361)

`sizeof(type)` is folded by the parser with Metal's layout, and `sizeof expr` is sized by sema from
the operand's declared type; every accepted size was compared with `xcrun metal`. A refusal stands in
for a size mslc cannot give with certainty. Apple accepts, and mslc refuses:

- `sizeof(x)` as an array length or attribute index (#369) where `x` is a name the parser holds no
  type for: an `auto` variable, a texture or sampler, a parameter of a function template instance,
  a member (`sizeof(s.a)`), a name a struct body's own field hides, or an element of a vector or
  matrix. `x`, `x[i]` and `*x` of a declared local, parameter or file-scope object work and are
  sized from the innermost declaration the name finds.
- Operands whose type sema cannot read from the source (#370). It types an operand without building
  it, so nothing in it runs (`sizeof(i++)` leaves `i` alone and emits nothing), and gives the same
  size as Apple (compared by value) for names, elements, members, literals, casts, unary and binary
  operators (integer promotion, the usual conversions, a packed vector keeping its type as the left
  operand or beside a scalar), `?:` of scalars or of equal vectors, assignments, `++`/`--`, comma,
  `S{...}`, and a call of the one function its name finds. Still refused: a call whose name has more
  than one function, a template or a library function beside it; `?:` of arrays or of different
  structs; pointer arithmetic other than `p + n`, `n + p`, `p - n`; `&x`; a vector with a scalar
  of another type (`f3 * 2`), vector comparisons, shifts, `!` and `&&`, and every matrix arithmetic
  form (`m * m`, `m * v`, `v * m`, `m * 2.0f`); before #370 these were built and discarded and sized
  correctly, so they are a regression in reach, kept refused until their typing is modelled; a shift,
  `%` or bitwise operator of a float (Apple rejects them too); a vector assignment from a scalar
  (`f3 = f`) or a vector compound assignment (`f3 *= 2`); a pointer parameter of a helper function in an operand that is
  more than the bare name (it is bound like a local array).
- Operands Apple rejects are refused too, not sized: a compound assignment whose operator the operands
  do not take (`i <<= f`), `++`/`--` of a bool, a write to a const object, a struct assigned to an
  int, a call whose argument is not typable or does not convert to the parameter, a comma whose left
  side is not an expression, and a swizzle past the vector's width (`f2.z`) or mixing `xyzw` with `rgba`.
- A call to a function declared but never defined, inside sizeof (Apple does not need the body).
- A constant expression where the unsigned sizeof would wrap: `-sizeof(int) + 8`, `sizeof(int) - 8`
  (Apple rejects the latter), a negative operand beside it, or a cast that truncates it.


## A helper with a local `constexpr sampler`, reached by two entry points, is invalid SPIR-V (#167)

A local `constexpr sampler L(...)` declared inside a helper (not the entry point) is reserved only
for the entry point whose own body names it, and the helper is emitted once per stage. Two entry
points of one stage that both call the helper share one copy, which uses the first entry's sampler
variable: spirv-val reports "Interface variable ... is used by entry point 'g' ... but is not
listed as an interface". Apple accepts it. Identical on master; found while reviewing #167.
Reproduction: a helper `look(texture2d<float> t) { constexpr sampler L(filter::linear); return
t.sample(L, float2(0.25)); }` called from two fragment entries. A fix has to reserve helper-local
samplers per entry and mark the helper sampler-dependent (`_samplerDependent`), as for a file-scope
sampler; the single-entry case is valid today and must stay so.

## Empty structs (#376)

An empty struct as a value (parameter, argument, return, local, member, array element, program-scope
constant) is lowered with one placeholder `uint` member so Mesa's SPIR-V front end accepts it; sizeof
and buffer layout keep Metal's size 1, and a runtime array of them has ArrayStride 1. Not covered:
inheritance from an empty base, a class template and `return {};` are refused by the parser, a struct
with a struct member inside a buffer is refused, and a buffer of empty structs is only validated with
spirv-val, not run (diffcheck has no scalar layout for it).


## Anonymous unions in a struct (#478)

An anonymous `union { ... };` (also `__extension__ union`) in a struct body is lowered: the struct holds the union as
one byte array at the union's offset, and a member is read or written through a pointer of its own type at its byte
offset in it (every alternative starts there; an anonymous `struct { ... };` inside the union is one alternative; the
struct's size is the largest alternative, as `sizeof` and Apple agree). Checked against Apple by execution (a
read-write probe on a device buffer, byte-identical on the Apple GPU and lavapipe, which the diffcheck harness cannot
do itself: it reads buffer layouts from the SPIR-V and sees bytes where the union is).

- Refused, with a diagnostic: a value of such a struct (a local, a copy, an argument, a return, a brace
  initializer, a file-scope constant, a member of another struct or an array of it), because a value has no byte storage for the alternatives to share; a
  union member that is not a scalar or a vector (an array, a matrix, a struct, a packed vector, a bool); a union
  nested in a union; an anonymous struct outside a union; a union with a declarator (`union { ... } u;`).
- Not lowered: `union U { ... };` and `typedef union { ... } T;` as a type of their own. ggml's `iq1m_scale_t`
  (`typedef union { half f16; uint16_t u16; }`, used as a local that is written through one member and read
  through the other) is the one that stops the ggml kernels now.

## Texture bounds, storage-texture mips and sampler values Apple accepts (#488)

**Out-of-bounds texel access is unguarded.** `t.read(uint2(...))` on an access::read texture is a bare
`OpImageFetch` and every `write` is a bare `OpImageWrite`. MSL says an out-of-bounds read returns 0 and an
out-of-bounds write is ignored; Vulkan guarantees that only with `robustImageAccess` (or
`robustness2`) enabled on the device, and otherwise the access is undefined. Lavapipe is robust: a
read-back of a 4x4 `r32f` read at `tid + 1000` returned 0 and a write at `tid + 3000` left the image
untouched. A driver without the feature may read garbage or fault. The host (indium) has to enable the
feature; mslc adds no bounds check.

**Storage-texture mips.** The literal `0` is accepted as the mip argument of `write`, `read`, `get_width`,
`get_height` and `get_depth` on access::write and access::read_write textures (a Vulkan storage image view
is one level, so level 0 is the bound level). Any other level, or a non-literal, stays an error: Apple
accepts it and the view has no other level to give. `get_num_mip_levels()` on those textures is the
constant 1. This diverges from Apple, which answers the full level count of the bound texture; a shader
that loops over it on a mipped storage texture sees one level.

**Samplers.** `max_anisotropy(0)` records anisotropy 1. `lod_clamp(a, b)` with `a > b` records
`lod_min = lod_max = b`: Apple computes `min(max(lod, a), b)` (measured on the Apple GPU: `lod_clamp(2, 1)`
returns level 1 for every lod) and a Vulkan sampler needs `maxLod >= minLod`. `reduction::weighted_average` is the default and records nothing. Still
refused, although Apple accepts them: `reduction::minimum` and `maximum` (no reflection field),
`filter::bicubic`, `max_anisotropy` above 16 or negative, a negative `lod_clamp` lower bound.

A float array index (`t.sample(s, uv, 1.7f)`, also read, gather, write and a multisampled sample index)
converts to uint by truncation, as in C++. `OpConvertFToU` is undefined in SPIR-V for a negative or NaN
float; lavapipe was only checked to match Apple on in-range values.

## texture_buffer is compile-checked only, not run against Apple (#359)

`texture_buffer<float|half|int|uint|short|ushort, access::read|write|read_write>` lowers to a Dim
Buffer image (read: sampled, SampledBuffer, OpImageFetch; write and read_write: storage, ImageBuffer,
format-less OpImageRead and OpImageWrite) with a scalar uint or ushort index and OpImageQuerySize for
get_width. Probes pin the SPIR-V and the `TextureBuffer` reflection kind (descriptor_type
UniformTexelBuffer or StorageTexelBuffer). Neither diffcheck host (metalhost.mm, vkhost.c) binds a
texel buffer, and kernel mode skips textures altogether (#366; texel buffers are #378), so no value has been compared with
Apple's. Refused, though Apple accepts them: an array of them (texture atomics on one lower; see "Texture atomics"). Refused like Apple: access::sample, an int or float index, a lod, get_height,
get_num_mip_levels, sample and the other sampling methods, and a char or vector element type.

## Texture and sampler locals are names, not values (#358)

`texture2d<float> b = a;`, `auto b = a;` and `sampler t = s;` (also `const`, `thread`, an alias of an
alias, a local named like a file-scope sampler, an alias of a helper's own parameter) bind the new name
to the descriptor the old one has: no variable, no binding and no reflection entry is added. The
initialiser has to be a bare name, of the same kind, element type, depth, multisampling and access
(Apple refuses a mismatch too). Apple treats a texture or sampler as a run-time value, so what it
accepts and mslc refuses is everything that would make the descriptor a run-time choice, each with a
diagnostic: assigning to a texture or sampler local or parameter (`b = a2;`, also `sampler t; t = s;`), an initialiser that is not a name (`c ? a : a2`), a
texture local with no initialiser or a default-constructed one, a self-initialised one, an
array of textures, a texture as a struct field, a texture local in a `for` initialiser
or beside a second declarator, `auto` from a conditional, a copy of a sampler at file scope, and a
template parameter deduced from a texture (`template T q = t;`). Other Apple forms refused:
brace or paren initialisation of a texture or sampler local (`b{t}`, `b(t)`, `sampler u(s)`,
`= {s}`), `thread auto& b = t;`, and a struct texture member picked by a conditional. A dead chain (`sampler u = t;` never sampled) still lists
the embedded sampler it names, which Apple would not record.

## Structs of texture and sampler pointers

A struct whose members are all thread pointers to textures and samplers, or such structs (ANGLE's `TextureEnv<T>` and
the struct of them its WebGL shaders pass to every function), is a set of names for descriptors, resolved while
compiling as a texture pointer is. A local of it is declared without an initialiser (or as a copy of another), and
each member is bound by an assignment `s.texture = &t;` (or a call that returns the address). A function that takes
one by reference or by value is emitted once per set of descriptors it is given, and the struct is not a parameter
of the SPIR-V function. A texture or sampler type is a template argument (`TextureEnv<texture2d<float>>`), and a
function template deduces T from `TextureEnv<texture2d<T>>` and from a texture taken by `thread T&`. Tests:
`tests/probes/textures/texture_env_*`.

Apple accepts, and mslc refuses (each a loud error): a member assigned under a condition or in a loop (relative to
the declaration), assigned twice, or read before it is assigned; passing a struct one of whose members is not
assigned; assigning a member of a parameter's struct; passing a struct built from a helper's own texture
parameters to another function; assigning a whole struct (`a = b;`); a struct that mixes texture or sampler
pointers with other members; and a constant reference parameter of such a struct. A texture or sampler member
that is not a pointer makes the struct an argument buffer (next section).

## Argument buffers (#450)

A `constant S&` or `device S&` entry point parameter whose struct has a texture or sampler member, or a member
with `[[id(n)]]`, is flattened: each member is a binding of its own and the reflection's `ArgumentBuffer` entry
says which `[[id]]` it is (design: `docs/argument-buffers.md`). Tests: `tests/probes/argument_buffers/`.

A struct of pointers only, with no `[[id]]`, is a plain buffer (its addresses are read from memory), though the
specification calls it an argument buffer; one `[[id]]` flattens it (`docs/argument-buffers.md`).

Apple accepts, and mslc refuses (each a loud error): a data member (scalar, vector, struct) in the argument
buffer, an argument buffer nested in another or behind a pointer member, a pointer parameter (`constant S*`,
Tier 2 indexing), taking it by value, passing or copying it as a whole, shadowing its name with a local, and an
C array of textures or samplers (write `array<T, N>`), an array of pointers, and a literal index past the end.

`array<texture2d<float>, N>` and `array<sampler, N>` members are descriptor arrays with a descriptor count of N
(#451). A non-literal index is a non-uniform descriptor index: the module declares `ShaderNonUniform` and the
`...ArrayDynamicIndexing` and `...ArrayNonUniformIndexing` capabilities of the resource kind, and the index, the
access chain, the loads and the sampled image carry `NonUniform`. A literal index declares none. In a module with a descriptor array (a helper is emitted once, whichever entry point reaches it first), a helper's texture and sampler parameters
load non-uniform too, since one emitted function cannot tell a uniform argument from a varying one. The host
features and limits are listed in `docs/argument-buffers.md`. mslc does not decide uniformity: it treats every
non-literal index as non-uniform, so a `uniform<T>` index costs nothing extra but gains nothing either. Value
comparison against Apple's GPU is not done: diffcheck skips argument buffers until its hosts feed them.

## Pointers and references to textures and samplers

`thread texture2d<float>* p = &t;` (also for a sampler), a thread pointer or thread reference parameter of a helper,
and a helper returning a thread pointer or reference to one are names for a descriptor resolved while compiling, as
a texture local is: `*p`, `p[0]`, `p->sample(...)` and `&t` reach it, and a call to such a returning helper is
resolved from its one return statement (with its parameters bound to the arguments' descriptors) instead of being
emitted. The module is the one the same shader written with plain names gives. Tests: `tests/probes/texture_*pointer*`,
`tests/probes/helper_texture_*`.

Apple accepts, and mslc refuses (each a loud error): reassigning a pointer, a pointer from a conditional, `p[n]` for
n other than 0, a pointer-returning helper whose body is more than one return statement or that takes a value that is
not a texture or sampler, an overloaded such helper, and a pointer to a pointer.

## `metal::array<T, N>` (#362)

`array<T, N>` (also `metal::array`, and a `typedef` of it) is read by the parser as the array `T[N]` with
`Type::isStdArray` set, an array of arrays as a multi-dimensional one. Layout is `T[N]`'s (sizeof, member
offsets and buffer round trips were compared with Apple's compiler by value, with a negative control). What it adds
over a C array is value semantics, all compared by readback against Apple: a copy, `a = b`, `a = {1,2,3}`,
`array<T,N>{...}`, `= {{1,2,3}}`, a by-value parameter, a `thread` reference parameter, a return (also a
braced `return {...};` for any helper), an element of a returned array (`f()[i]`), a struct member as a whole, a
file-scope `constant` array, a threadgroup local, `size()`, `max_size()`, `empty()`, `front()`, `back()`
(folded by the parser for a declared array, so `a.size()` is an array length or a loop bound).

Apple accepts, and mslc refuses (each is a loud error):

- `device`, `constant` or `threadgroup` pointers and references to an array (`device array<float,4>* b`), and any
  `array<T,N>` entry point parameter: a buffer holds the array in a struct (which works).
- `thread array<T,N>*` helper parameters, `array<T,N> a[2]` (an array of them), and a member of that kind.
- `auto b = a;`, `a.data()`, `a.fill()` (Apple has none), `a == b` (Apple rejects it too), `array<T,0>` (Apple
  gives it the size of one element), a constant index past the end (Apple takes it, as undefined behaviour).
- `array<T,N>` in a function template signature (class template argument deduction is #341), a `using` alias,
  class template argument deduction (`array a = {1.0f}`: Apple rejects it too).
- `array<bool,N>` and `array<packed_float3,N>` as a member of a struct that lives in a buffer (the existing
  array-member layout limit; a struct used only as a local value with one compiles), an array
  of structs as a member of a struct, brace elision into the array member of a struct (`W w = {1,2}`), and a
  member of a temporary indexed (`mk().a[i]`).
- A matrix element of an array of matrices written through (`c[1][0][0] = x`, as for a C array).
- A pointer or reference to a matrix column (`device float4 *c = &o[i][1];`): Apple takes it, mslc stops at
  "& of something that is not a whole buffer or one of its elements". Stores to an element or a column
  of a buffer, struct-member or threadgroup matrix (`o[i][1][2] = x`, `o[i][3] = v`, `.xy`, compound, `++`) are lowered.
- `alignof(array<...>)`; `f().size()`, `f().back()` and the other member calls on anything but a declared
  object (the parser folds only a declared name, element or member); `array<A,2> n = {a, b}` (arrays as
  elements of a braced list); `typedef array<float,3> v3; v3 m[2];`; `array<float,3> a{...}` and `b(a)`
  (brace and paren initialisation of a declaration); the chained assignment `b = a = c`.

Accepted though Apple rejects or reports them differently: an unqualified `array<float,3>` without
`using namespace metal`, `metal::array` without the include, `volatile array<...>`, and a file's own
`struct array` or `constant int array` beside `using namespace metal` (Apple reports the name ambiguous).

mslc zero-fills `array<T,N> a;` where Apple leaves it uninitialised; a read before a write differs only where
Apple's value is undefined.

## Class template instances named from a function template (#341 slice 5d)

- A member template of a seeded instance that names another instance (`Outer<T>::m` naming `Box<U>`, with
  `Outer<float>` made before `Box<float>`) is refused with "argument types are declared after the template".
  Apple accepts it. The seeds are made in request order and a member template captures its names when the
  struct ends. The message is wrong for this case; the refusal is loud.

## `metal::fast::` and `metal::precise::` lower as the plain functions

A call of one of the functions both scopes declare (of those mslc lowers: abs, acos, asin, atan, atan2, ceil,
clamp, cos, distance, exp, exp2, fabs, floor, fma, fmax, fmin, fmod, fract, length, log, log2, max, min,
normalize, pow, powr, rint, round, rsqrt, saturate, select, sin, sqrt, tan and trunc) is that function on float: a scalar of another
type converts to float and a vector of another type is refused, as Apple's float-only overloads do. The
instructions are the plain function's, with the precision Vulkan gives them. Neither variant's bound in the
MSL specification is promised; the fast variants are what Apple's default fast math compiles the plain names
to, so they are the closer of the two. A function both scopes declare that mslc does not lower (sinh, cospi
and so on) is refused like its plain name. Tests: `tests/probes/builtins/math_fast_*`.

Where this differs from Apple:

- A function named through a using declaration or directive (`using metal::fast::clamp;`,
  `using namespace metal::fast;`) is recorded under its bare name, so it gets the plain function's typing:
  `clamp(5, 0, 3) / 2` is 1 where Apple, converting to float, gives 1.5. A wrong value, not a refusal; it was
  the same before the qualified spelling was lowered.
- False refusals: `fast::select` of two scalars of different types (`select(1, 2.0h, c)`), and a bool argument
  (`fast::select(true, false, c)`, `fast::abs(true)`). Apple converts each to float.

## Deduced return types (`auto f(...)`)

A helper or function template declared `auto f(...)` takes the type of its first return's value, as C++ deduces it
([dcl.spec.auto]); a later return has to give the same type, and a function no return gives a value to returns void.
The body is emitted at the first call, inside the caller's, so the type is known there; it is put after the caller's
body. Tests: `tests/probes/helpers/helper_auto_return_*`.

Apple accepts, and mslc refuses (each a loud error):

- `auto&`, `const auto&`, `auto*`, `decltype(auto)` and a trailing return type (`auto f() -> T`).
- A deduced return of an enum value (Apple deduces the enum), an array, a pointer or a resource.
- A member of the result of a call whose auto return type is not known before the call is emitted: a function
  template, an overloaded name, or a helper with a thread or threadgroup pointer parameter (`f(a).x` there; one
  non-overloaded helper without such a parameter works). The diagnostic misleads: "\".x\" swizzles a value that is
  not a vector". Assigning the call to a local first works.
- `sizeof(f(x))` before any call of `f` ("sizeof of this expression is not lowered").
- `return g();` where `g` returns void (C++ deduces void): "a call to \"g\" returns void and has no value".
- An auto function declared with no body ("declared auto with no body here").
- `auto` member functions of a struct.

## Explicit instantiation of a helper function template (#341)

- `template float f<float>(int);` (a signature that matches no instance of `f`) is accepted and ignored; Apple
  rejects it. Only the name is checked, and nothing is emitted, so the result is harmless.

## `typedef decltype(...)` is lowered only for an entry-point template (#481)

`typedef decltype(k<args>) k_t;` followed by `template [[host_name("n")]] kernel k_t k<args>;` is lowered: the
typedef stands for the specialisation's parameter list, and each instantiation must match its own specialisation,
as on Apple. A `decltype` of an expression, a helper or a non-entry template, a decltype used as an ordinary type, and a
function typedef used anywhere but an explicit instantiation are refused. The ggml kernels that use this pattern still
stop on other constructs in their bodies (a cast to a qualified type). Tests: `tests/probes/templates/template_decltype_typedef_*`.

Also recorded under #481, both pre-existing or adjacent:

- A specialisation instantiated twice under two host names is accepted
  (`template [[host_name("x")]] kernel void k<float,2>(...); template [[host_name("y")]] kernel void k<float,2>(...);`).
  Apple rejects the duplicate explicit instantiation; mslc emits two entry points.
- A function typedef used as a pointer parameter type (`t* p`) gives an unrelated pointer-parameter message.

## Linear sampling of inf and NaN texels differs from Apple (#374, diffcheck)

- With the edge input profile (inf and NaN texels), a `filter::linear` sample gives a number on Apple where
  lavapipe gives NaN, so `embedded_sampler_linear.metal` and the linear output of
  `embedded_sampler_clamp_to_zero.metal` cannot be compared on that profile. Measured example, `embedded_sampler_linear`,
  `outA` element 5 offset 92, seed 1: Apple `-6.7059e-07` (0xb5340298), mslc on lavapipe NaN (0x7fc00000); element 0
  gives Apple `inf` against NaN. The likely cause (not isolated) is a zero filter weight times an infinite texel,
  which lavapipe evaluates to NaN and Apple apparently skips. Both probes therefore declare `cases=1` (the moderate,
  finite profile) with a per-buffer `DIFFCHECK-ULP`. Whether real shaders can see it is open: it needs a texture
  holding inf or NaN.

## Sample `bias` and `min_lod_clamp` in vertex and kernel functions (#360)

- Measured on Apple M1 Pro GPU across multi-mip textures (4-level 8x8 RGBA32F, RGBA16F, RGBA32S/Uint,
  RGBA16S/Uint, 2D array, 3D, cube, cube array, depth2d/array/cube/cube_array `sample` and `sample_compare`,
  nearest and linear mip filters, anisotropy, runtime `lodMinClamp`/`lodMaxClamp`, `int2` offsets, and helpers):
  in both vertex and kernel functions, plain `sample` reads level 0, `bias(b)` reads level `b` (clamped to `[0, max]`
  and the sampler's `[lodMinClamp, lodMaxClamp]`), `gradient*` with `min_lod_clamp(m)` clamps the gradient LOD to `m`,
  and `min_lod_clamp(m)` without gradients is ignored (both alone and alongside `bias(b)`).
- mslc matches that hardware behaviour (`Lod = b` for `bias(b)`, `Grad | MinLod` with gradients, and dropping
  non-gradient `min_lod_clamp` in vertex and kernel). Two assumptions remain: negative `bias(b)` clamps to 0 only
  when the host sampler's `minLod >= 0`, and dropping non-gradient `min_lod_clamp` assumes other Metal GPUs ignore it
  in vertex and kernel stages the same way Apple M1 Pro does.
- A library helper (`--compile-library`) naming `bias` or non-gradient `min_lod_clamp` still fails with `StageError`
  because fragment callers emit `Bias`/`MinLod` on `OpImageSampleImplicitLod` while vertex/kernel callers lower them
  to explicit `Lod`.

## Casting a 4-component vector to a 3-component one

`float3(v4)` and `(float3)v4`, within one component type, keep x, y and z as Apple does: a `float3` has the size
of a `float4`, and Apple refuses a vector cast only between vectors of different sizes. The cast is an
`OpVectorShuffle`. Tests: `tests/probes/expr/cast_vector_three_from_four_*`,
`tests/probes/fold/file_scope_constant_vector_three_from_four_rejected`.

Apple accepts, and mslc refuses (each a loud error):

- `int3(v4)` of a `float4`, which Apple reinterprets (its LLVM has a `bitcast <4 x float>` to `<4 x i32>`, and
  `int3(float4(1.5, ...)).x` is 1069547520). Lowering it needs an `OpBitcast` to the 4-component vector of the
  target's component type before the shuffle.
- The cast in a file-scope constant, `constant float3 c = float3(float4(1.0, 2.0, 3.0, 4.0));`, which the constant
  folder refuses with "a vector built from 4 components needs 3".

Measured with `xcrun metal` 32023.922 and on an Apple M5 Pro GPU.

## `[[render_target_array_index]]` and `[[viewport_array_index]]` as a fragment parameter

Both attributes lower on a struct field of a vertex output and of a fragment `[[stage_in]]` struct (#453): BuiltIn
`Layer` or `ViewportIndex`, a scalar `uint` or `ushort`, no Location, `Flat` on the fragment input. The direct form,
`uint l [[render_target_array_index]]` as a fragment parameter, is still refused with `unsupported attribute`;
Apple accepts it. The diffcheck probe draws to a single-layer target, so the layer and viewport it reads back are
0; a nonzero layer is not compared against Apple.
## `[[sample_mask]]` on a fragment `stage_in` struct field

The parameter form, `uint m [[sample_mask]]`, lowers (#456) to BuiltIn `SampleMask`, read at element 0 of Vulkan's
one-element array. A `[[sample_mask]]` field of a fragment `[[stage_in]]` struct is still refused ("not lowered
yet"); Apple accepts it. The diffcheck probe draws to a single-sample target, so the mask it compares is 1.
## `short`, `ushort`, `char` and `uchar` vertex attributes

An 8 or 16-bit integer `stage_in` attribute lowers (#457) as the 32-bit int or uint component Vulkan makes of the
matching vertex format, narrowed where used. The diffcheck graphics probe compares `short` and `ushort` (1 to 4
components) against Apple; `char` and `uchar` compile and validate, but the diffcheck hosts have no 8-bit vertex
formats, so they are not compared with Apple.
## Extra-corpus files Apple's compiler rejects as written

A sweep of 22 shaders from an unrelated Metal test set compiled every file mslc can and compared each failure with
Apple (`xcrun metal`). Two files do not compile on Apple either, so mslc's refusal is right and nothing is to fix:

- `interface.metal`: its `Varyings` struct has `float clip [[clip_distance]] [2]` and is also the fragment
  `[[stage_in]]` struct. Apple reports `type 'Varyings' is not valid for attribute 'stage_in'`; mslc says the same.
  With the clip field removed Apple accepts the file, and mslc compiles it once #453, #455, #456 and #457 land.
- `texture_atomics.metal`: `layers.atomic_store(id.xy, id.z + 1u, uint4(2u))` has the arguments in the wrong order;
  Apple's `atomic_store` takes the colour first, `atomic_store(uint4(2u), id.xy, id.z + 1u)`. Apple reports
  `no matching member function`; mslc reports a coordinate type error. The corrected line compiles on both.

`language.metal` (struct `operator+` and `operator*`, #454) is accepted by Apple and still refused by mslc.
## Operator overloads on structs: only the binary operators are lowered (#454)
## Operator overloads on structs: binary and unary + - ! ~ are lowered (#454)
## Operator overloads on structs (#454, #459, #469, #470)

A unary, binary or compound-assignment expression, an assignment `=`, a `++`/`--` step and a call `s(args)` on a
struct is the call of its operator function: the left operand's member (`operator=` is member-only) when its struct
has one, else a free function found by argument-dependent lookup. Lowered: `+ - * / % & | ^ << >> < <= > >= == !=
&& ||`, unary `+ - ! ~`, `=`, `+=` and the other compound forms, prefix and postfix `++` and `--`, `operator()`,
`operator[]` in read contexts (including overloaded `const`/non-`const`/`const constant` and index-type overloads,
with `this` qualifier and address-space ranking), and several members of one operator (overloaded by their
parameters). Without a user copy `operator=`, assigning the struct keeps the implicit copy. The unary and binary
forms of a symbol are different functions. `&&` and `||` evaluate both operands, as in C++. A reference-returning
operator returns a copy of what it refers to, as any helper that returns a reference does. Tests:
`tests/diffcheck/kernel/struct_*operators*.metal`, `tests/diffcheck/kernel/struct_index_overload.metal` and
`tests/diffcheck/kernel/struct_copy_assignment.metal` (compared with Apple by value), `tests/probes/overloads/operator_*`,
`tests/probes/types/struct_operator_subscript_*`.

Apple accepts, and mslc refuses (each a loud error):

- Any other operator function (`->`, `,`, conversions, `new`).
- Assigning a braced list (`a = {5.0}`) to a struct with `operator=` or `op=`: write `S{...}` instead.
- Assigning a struct `T` or `array<S, N>` whose member or element has a user-defined copy `operator=` (when `T` has
  no matching copy `operator=` of its own): refused rather than silently doing a raw copy.
- `(a = b) = c`, `(a += b) += c` and `++(++a)` when the operator returns a reference (`A&`): the receiver is the object
  the first call refers to, and mslc returns a copy of it. (The value of one step or assignment, `V c = ++a;`,
  `a = b = c;` or `(a = b).x`, is lowered, as the copy the operator returns; an operator that returns by value chains.)
- An operator on an enum (`int operator|(E, E)`): the declaration is refused, since only struct operands dispatch.
- A member and a free operator of one symbol on the same struct (member `operator*(float)` plus free
  `operator*(V, V)`): the member hides the free one, where Apple chooses by the arguments.
- An operator only declared (a library import) or declared below its use is refused at the use.
- A non-const `thread T& operator[](I) thread` whose body is statements then one final `return <place>;` is inlined
  where what it refers to is used as a place, so the caller's own object is named and not a copy: writes (`a[1] = 5.0f;`,
  `a[2] += 2.0f;`, `++a[3];`, `o[1].val = 42.0f;`, an element or swizzle of a returned vector, `w[1][3] = x`), the value
  of `a[i]++` and `++a[i]`, `thread T& r = a[1];` (a const reference too), `a[1]` passed to a `thread T&` parameter, a
  second `operator[]` (`m[1][0]`), a non-const member function or a user `operator=`/`op=` called on it (`o[0].add(x)`,
  `o[0] = x`), and a write on a prvalue receiver (`S{...}[1] = 9.0f`, which lands in the temporary, as on Apple).
  Compared with Apple by value in `tests/diffcheck/kernel/struct_operator_subscript_places.metal`,
  `struct_operator_subscript_reference_arguments.metal`, `struct_operator_subscript_body_reads.metal` and
  `struct_operator_subscript_write.metal`, which ctest
  runs (as `diffcheck/kernel/<name>`) only in a build configured with `-DMSLC_DIFFCHECK=ON`; the probes alone do not
  compare values. A read that needs no place (`x = a[1]`) still calls the function.
  Still refused, each with a diagnostic (remaining `cristim/mslc#470` work; Apple accepts all of them):
  - a body with a branching, conditional (`return c ? x : y;`) or loop return, used as a place. A Function pointer
    cannot be returned by an OpFunction or merged by OpPhi under Vulkan 1.3, so only the single-terminal-return
    form is inlined; an `operator[]` that calls itself (`(*this)[i]`) cannot be inlined either;
  - `&a[1]`, and `thread S* p = &a; (*p)[1] = x` or the read `const thread S* p = &a; (*p)[1]` (a pointer to a
    struct local is not lowered, with or without `operator[]`); `sizeof(a[1]++)`;
  - `a[1]` passed by reference (it is copied in and out, like an element): to a function with more than one
    candidate or to a function template that deduces from it (`gen(a[1])` with `thread T&`); beside another
    reference argument on the same object, distinct elements included (`f(a[1], a[1])`, `both(a[1], a[2])`,
    `both(m[1][0], m[1][1])`, `g(a[1], a)`); and beside a by-value argument that calls, on the same variable, a
    non-const `operator[]` whose body may write the member the copied-in place lies in. The body is read by its
    shape: an assignment, a step or a library output parameter (`sincos`, `modf`, `frexp`) names the member it
    writes, through a reference local too; a non-const member function of the struct itself, a function taking
    a reference or a pointer (a member's member function too), a store through `*this`, or a call that cannot be
    named may write any; a member's own non-const member function or `operator[]`, or an operator on a struct member, may write that member. So `addTo(a.v[1], a[2])` is lowered
    when the body only reads (`return in.v[i];`, `v[min(i, 3)]`, a by-value helper, a const member function) or
    writes another member (a counter, also in an `if`, a loop or a `switch`), and refused when it writes `v` or
    calls `idx(i)` non-const. An argument that itself goes through `operator[]` (`h(a[1], a[2])`) may lie in any
    member, so any write in the body refuses it. The test is by member and by shape, so these are refused too,
    where the base compiled them correctly: a body writing `v[0]` beside a copied `a.v[2]`, or another element of an
    array member (`a.subs[1].val` beside `a.subs[0][1]` with a writing nested operator); a write in a branch or a
    `switch` case that is not taken at run time;
  - a write through `operator[]` on the object a call returns by reference (`same(a)[1] = x`) or on a conditional
    (`(c ? a : b)[1] = x`);
  - `device T&` and `threadgroup T&` returns, and `device` or `threadgroup` qualified member functions at all (so
    `operator[]` on an object in device or threadgroup memory); only `thread` and `constant` ones are lowered;
  - a named member function returning a reference (`thread float& at(int) thread`, "expected a field name"), and a
    reference-returning `operator[]` defined outside its struct;
  - an `operator[]` member template, and the call spelled `a.operator[](i)`;
  - a free function or member function returning a reference as a write target (`ref(x) = 5.0f;`, `(a += b) += c`);
    `++(++a)`; `(x = 3.0f) += 2.0f` on any place.
  Not refused, and different from Apple: a const reference bound to what an `operator[]` that cannot be inlined, or one
  returning a const reference, refers to is a copy made at the declaration, so it does not see a later store.
  The same object under two names (`thread S& b = a; f(b[1], a.v[1])`, `addTo(a.v[1], b[2])` with a writing operator)
  is not noticed, as for any reference argument ("Two names for one object").
  Refused as Apple does: an `operator[]` (or any function) returning a non-const reference to a vector element, a
  defaulted `operator[]` parameter, more or fewer than one parameter, a free or static `operator[]`, and a write,
  step or non-const reference through a by-value or const-reference `operator[]` or on a const object (a const
  local, member, reference parameter or prvalue with only a non-const `operator[]`; the wording varies with the use). `auto& x = a[1]` is accepted without an address space, as any such reference is.
- A unit that declares operator functions reads the operands of every operator expression for a struct type, and an
  operand that is a call among overloads differing in return type is then refused where it was not.

## Atomic memory order spelled as a cast

`memory_order` has one enumerator, so Apple accepts any constant that evaluates to it as the order
argument of an `atomic_*_explicit` function. mslc accepts the enumerator spelled `memory_order_relaxed`,
`metal::memory_order_relaxed`, `memory_order::memory_order_relaxed` and
`metal::memory_order::memory_order_relaxed`, and rejects the rest, including `(memory_order)0`,
`memory_order(0)` and a `constexpr memory_order` constant. Apple rejects a non-constant order, a plain `0`
and `memory_order_seq_cst`, as mslc does. A local variable of type `memory_order` does not parse yet.

A local variable that shadows the enumerator is not noticed: `uint memory_order_relaxed = 3;
atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);` compiles in mslc and Apple rejects it. The order
check compares the spelled name, and looks up only file-scope constants.

## C++-spelled function attributes: what stays refused

`[[kernel]]`, `[[vertex]]`, `[[fragment]]` (alone, in a list, repeated, in a namespace), `[[early_fragment_tests]]`
(EarlyFragmentTests execution mode; with a `[[depth]]` output it is refused, as Apple does),
`[[max_total_threads_per_threadgroup(n)]]` (validated, dropped: it has no SPIR-V effect) and `[[visible]]` /
`[[stitchable]]` on helpers are lowered. Still refused with a "not lowered" diagnostic: `[[host_name("s")]]` on a
non-template function, `[[user_annotation("s")]]` and `[[required_threads_per_threadgroup(x,y,z)]]` (Apple takes
both only at `-std=metal4.0`, and mslc has no language-version switch), a namespaced spelling such as
`[[metal::kernel]]` (Apple accepts it), `[[post_depth_coverage]]`, and `[[visible]]` / `[[stitchable]]` on an entry
point. `[[max_total_threads_per_threadgroup(-1)]]` is accepted by Apple and refused here (the argument must be 0 to
4294967295). The maximum is validated but not enforced against `--local-size`: a kernel with a maximum of 8 and
`--local-size 256` compiles, where Apple fails at pipeline creation. A prototype of an entry point (`kernel void k(...);`) does not parse either, with or without an attribute.

## uniform<T> is read as T, and some headers are still refused

`uniform<T>` and `make_uniform(x)` are read as `T` and `(x)` before parsing, since uniformity is only a
hint and mslc treats every value as non-uniform. Only a scalar or vector type name is rewritten: `bool`,
`char`, `short`, `int`, `long`, their `u` forms and `unsigned` spellings, `half`, `float`, and vectors of
them, alone or after `metal::`. Any other argument (`uniform<S>`, `uniform<float3x3>`, `uniform<device int*>`,
`uniform<array<..>>`, a typedef name) stops the parse, as Apple rejects those too. A variable named
`uniform` is never read as the template, and a user-defined `make_uniform` is kept.

mslc accepts what Apple rejects around it: `y += x` with `x` a `uniform<int>` (ambiguous in Apple), a member
access such as `.y` on a `uniform<ushort2>`, `make_uniform(n, 1)` (the comma expression becomes `(n, 1)`),
and `array<array<uniform<int>, 2>, 2> x = {{1, 2}, {3, 4}}` (Apple needs uniform elements). `is_uniform`
and `is_uniform_v` are not lowered.

`<metal_array>`, `<metal_numeric>`, `<metal_simdgroup_matrix>`, `<metal_config>`, `<metal_compute>`,
`<metal_simdgroup>` and `<metal_uniform>` read as `<metal_stdlib>`. Apple also accepts `<metal_interpolate>`,
`<metal_vertex_value>`, `<metal_pixel>`, `<metal_extended_vector>`, `<metal_quadgroup>`, `<metal_logging>`,
`<metal_raytracing>`, `<metal_imageblocks>` and `<metal_tensor>`; mslc still refuses them with
`cannot honour #include`, since the types they declare are not lowered and an include alone would hide that.

## Literal forms and alignof

Binary literals, digit separators, hex floats and single-character literals (`'a'`, `'\n'`, `'\x41'`, `'\101'`)
are read. A character literal is a `char`, as in Apple.

mslc refuses, loudly, what Apple accepts (some with a warning): a multi-character constant (`'ab'`), a character
code above 127 (`'\xff'`, negative in Apple), the escapes `'\e'` and `'\8'`, a long suffix on a hex float
(`0x1p1l`), and `alignof` of an expression other than a declared object (a GNU extension). A character literal
shifted far enough to overflow an int, such as `'a' << 28`, meets the existing "left shift of a constant
overflows" check, which Apple does not apply (`constant int x = 97 << 28;` compiles there).

## Over-accepts of Apple-invalid source that stay

A reference without an address space is still accepted: `void f(float& x)`, `const float&`, `T&` in a template, `auto& b = a`, a
struct member function's `S&` and a local `float& b = a`. Apple rejects every one with "reference type must have explicit
address space qualifier" (`thread float& x` is the valid spelling). About 150 probes spell references the C++ way, so
fixing it is a probe rewrite of its own and is left to a separate change.

## atomic<T> spellings, atomic_bool and 64-bit atomics

`atomic<int>`, `atomic<uint>`, `atomic<int32_t>`, `atomic<uint32_t>` and `atomic<float>` (with or without `metal::`) are read as
`atomic_int`, `atomic_uint` and `atomic_float`, and `threadgroup atomic_int c[4]` is lowered as a Workgroup array whose
elements `&c[i]` the atomic functions take (`tests/diffcheck/kernel/atomic_threadgroup_array_spellings.metal`). Still
refused, with a diagnostic: `atomic_bool` and `atomic<bool>` (Apple accepts both; it would be a uint holding 0 or 1, with a
bool conversion on every load, store and exchange), `atomic_ulong`, `atomic<ulong>` and `atomic<T>` of any other element
type, and a two-dimensional threadgroup atomic array. `alignof(T)` is not lowered for any type.

Apple accepts and mslc refuses (each is a diagnostic, not a miscompile): `atomic<bool>`, `atomic<long>`, `atomic<ulong>`,
`atomic<half>`, `atomic<uchar>`, `atomic<short>`, `atomic<uint2>`, `atomic<const uint>` and `atomic<enum type>`; `atomic<T>` with
a template parameter as T (and `atomic<T>` inside any template); helper functions that take or return a device or
threadgroup atomic pointer; a local pointer into a threadgroup atomic array (`p = &c[i]`); and `foo::atomic<uint>` where
`foo` is a namespace alias of `metal`. The diagnostics for a local atomic carry no line and column yet.


## Brace construction of vectors and matrices, `T()`, braced entry-point returns (#484)

`float4{1,2,3,4}`, `float2x2{float2, float2}`, `half4{...}`, `float{}`, `T()` (zero in every component) and `return {...}`
from a vertex, fragment or kernel entry point are lowered as the braced list of that type, as Apple does. Fewer elements
zero-fill the rest. The refusals match Apple's rejections: more elements than components, a vector element inside a
vector list (`float4{float2(1),2,3}`), a non-constant narrowing (`float4{1,2,3,i}` with an `int i`). Still refused where
Apple accepts: a matrix list of scalars with more than one per column (`float2x2{1,2,3,4}`; Apple ignores the excess, mslc
asks for one per column), and assigning a braced list to an existing vector (`a = {1,2,3,4};`).

Also refused loudly where Apple accepts, each a separate lowering and none a silent miscompile:
`float4{float4{1,2,3,4}}` (a braced list whose only element is a braced list of its own type: "nested scalar
initialization with excess elements is not lowered yet"), file-scope `constant float4 c = float4{...};` and
`= float4();`, `float4{1,2,3,4};` as a statement of its own, `sizeof(float4{})`, the C-style compound literal
`(float4){...}`, a struct default member initialiser (`float4 a = float4{1};`), `array<int,3>()` ("array<T, N> in an
expression is lowered as a braced list"), `S()` for a struct, `texture2d<float>()`, and a returned struct whose field is
itself a struct (refused as a stage-output type, not by the brace). `int{}`, `int{5}`, `short{3}` and `unsigned{5}`
work, as does the `vec<T, N>{...}` spelling.



## Partial ordering of `vec<T, N>` against `vec<T, 3>` (#499)

For two function templates that differ only in whether the length of a `vec` parameter is deduced (`vec<T, N>`) or fixed
(`vec<T, 3>`), mslc selects the one with the fixed length when both match, as C++ partial ordering does. Apple's compiler
reports such a call ambiguous, so mslc accepts a program Apple rejects. The scalar-against-vector case (`T` against
`vec<T, N>`) is ordered the same way by both.

## Deducing the length of `vec<T, N>`: defaults, length expressions and what is left (#499)

Measured against Apple (`metal -c -std=metal3.1`, metalfe-32023.864) and, for values, on the Apple GPU
(`tests/diffcheck/kernel/vec_length_deduction.metal`).

- A length with a default (`int N = 2`) is deduced first and takes its default only where nothing deduces it; a later
  default may read a deduced parameter (`int M = N + 1`, `bool B = is_same<T, float>::value`). A signature that needs the
  constant's value to be read at all (N as an array bound, `float a[N]`) is read with the default, as before.
- `vec<T, N + 1>` (any length that computes with a constant still to deduce, `(N)` included) deduces no length, as in
  C++: N comes from another parameter or an explicit argument, T is still deduced from it, and the instance's own
  parameter type decides whether the argument fits. It works in a return type, a parameter, a pointer and a class
  template argument (`Box<vec<T, N + 1>>`). Beside a template with a fixed length the call is ambiguous, as on Apple.
- A length expression that leaves 2..4 (`vec<T, N + 1>` for a `float4`, `N - 1` for a `float2`): Apple has vectors of 1
  and of 5 and more as types, so the template stays a candidate there. mslc has no such vector, and reads the
  instance's signature with a placeholder for it (a type no argument has), so the instance takes part in overload
  resolution as on Apple: a function beside it wins a tie (the template by value against a function by value, by
  const reference or by reference), and wins where the template cannot bind the argument. The call is refused loudly
  only where the template is what Apple chooses, measured with `sizeof` of the call: the template alone or beside a
  function that is not viable, beside a more general template (`T ext(T)`), beside a function that needs a conversion
  (`float4 ext(float4, int)` given a float), a template taking `thread vec<T, N>&` beside a const-reference function
  for a non-const lvalue, and explicit arguments (`ext<float, 4>(a)`).
- Around such a template, also refused loudly where Apple accepts: a member template beside an exact member function
  (`s.ext(a)`: a member function and a member template of one name are not one overload set in mslc); `sizeof` or
  `decltype` of the call (neither is lowered for a call whose type is not read from the declarations); a template
  whose body, not its signature, names the out-of-range vector, chosen as the only template. A pointer or a reference
  to the out-of-range vector as a parameter, in any address space, and a pointer to it as the return type, keep the
  template out and let the function beside it be chosen, as on Apple.
- A "no matching function" diagnostic can name the placeholder: `f(vec<T, N>, vec<T, N + 1>)` given two `float4`
  lists the candidate as `template f(float4,unlowered vec<T, 5>)`. The rejection itself matches Apple.
- Accepted where Apple reports an ambiguity: the out-of-range template beside a template with a fixed length
  (`vec<T, N + 1> ext(vec<T, N>)` beside `int ext(vec<T, 4>)`, `int q = ext(a)`). mslc orders the fixed length first,
  the same `vec<T, N>` against `vec<T, 3>` difference described above.
- Refused loudly where Apple accepts: a default that names `vec<float, N>` in a signature that also needs that
  default's value (`template <int N, int M = sizeof(vec<float, N>)> f(vec<float, N>, float a[M])`); a parameter
  spelled through an alias template (`template <typename T, int N> using V = vec<T, N>;` then `f(V<T, N>)`: "not an
  integer constant", or "no matching function" when N has a default); pointer arithmetic as the argument of a
  `device vec<T, N>*` parameter (`f(in + 1)`, as for any pointer value); and an index past the vector in a branch the
  deduced length makes dead (`if (N == 4) return a[3];` for a `float3`: mslc checks the index, Apple accepts).
- Refused loudly where Apple accepts: `enable_if` over a constant still to deduce in the signature itself
  (`enable_if_t<(N > 2), float> f(vec<float, N>)`; an `enable_if` in a later template parameter's default works), a
  class template instance over such a constant (`Pair<T, N> mk(vec<T, N>)`, listed above for parameters),
  `array<vec<T, N>, K>` and `const thread vec<T, N> (&a)[K]` parameters, `matrix<T, C, R>`, and a `device vec<T, N>&`
  parameter (a helper takes no device reference; with a length expression the parameter is refused once the length
  is known and in range, and `constant vec<T, N + 1>&` works).
- A reference to an array as a parameter (`T (&a)[2]`) is not lowered. In a function template it is ranked as the
  pointer `T a[2]` is, so a function beside the template is chosen where Apple chooses it (the template takes no
  `int`; it ties with a function taking the array as a pointer, and the function wins the tie). Where the template is
  chosen the call is refused, as is a referenced array whose length is a template parameter to deduce (`(&a)[K]`);
  Apple accepts both. The ranking ignores the array's length, so an array of 3 given to `(&a)[2]` is a refusal where
  Apple finds the template not viable. Outside a template the syntax is not read at all ("expected a parameter name").
- Accepted where Apple rejects (no wrong value): a packed vector (`packed_float3` read from a buffer) given to
  `vec<T, N>`, `vec<float, N>` or `vec<T, 3>`. Apple finds no matching function, as a packed vector is not a `vec`;
  mslc does not know a value argument was packed (see the `packed_float3` approximation above) and deduces `float3`.
  The same holds for a non-deduced length: `f(vec<T, N>, vec<T, N + 1>)` given a `float2` and a `packed_float3` is
  accepted, where Apple finds no match.

## alignas (#497, #500)

`alignas(N)` and GNU `__attribute__((aligned(N)))` raise alignment, and through it offsets, sizes and array strides,
on a struct (prefix, suffix and typedef spellings), a union (including an anonymous `union alignas(16)` and a
`struct alignas(16)` inside a union), a field, a class template head and its specializations, a local, a for-init
declaration (also `float(a)`), a file-scope constant (also after `[[function_constant]]`) and a file-scope sampler.
A forward declaration may carry `alignas` or `aligned`, with Apple's rules (it must be repeated on the definition,
and the values must agree). `alignof` takes a type, a declared name, a member (`t.b`, `p->b`, `T::b`), an address and
what it points at (`&x`, `&x + 1`, `*&x`, `(&t)->b`), arithmetic, a conditional, a call of a plain function or of a
function template (`tid(x)`, `tid<float>(1)`), `__alignof` and `__alignof__`; `sizeof` takes the same. A local array
length may be `sizeof` or `alignof` of any such expression (`float a[alignof(t.b)]`, `float a[sizeof(x)]` with `x`
auto): it is folded when the local is lowered.
Several specifiers combine by taking the largest. An `alignas` below the natural alignment is an error, as in Apple;
`aligned` below it has no effect, `aligned(0)` is refused and `aligned()` is 16;
`unused`, `used`, `deprecated`, `visibility`, `noreturn` and `const` are dropped, each with only the arguments Apple
takes for it, and every other attribute name is refused. Values follow Apple: 2^28 is honoured, 2^29 to 2^32 are accepted and ignored,
anything above 2^32 or not a power of two is refused. Layouts were compared against Apple's GPU in
`tests/diffcheck/kernel/alignas_layout.metal`.

`aligned` is also read (#502), with Apple's values in the probes `alignas_gnu_*` and its layouts compared against
Apple's GPU in `tests/diffcheck/kernel/alignas_gnu_layout.metal`:

- on a local, a for-init variable and a file-scope constant or sampler, before the type, between the type and the
  names, after a name and after its array length. On a variable it may be below the type's alignment, and `alignof`
  of the variable is then that value: `alignof` of a declared name is its `alignas` or `aligned` when it has one.
- on a typedef (`typedef float __attribute__((aligned(16))) f16;`, also before the type or after the name) and on an
  enum (after the keyword or the closing brace). The type gets that alignment and keeps its size; a member of it
  starts on it, a typedef of it inherits it, a template argument drops it, and `sizeof` pads an array of it at each
  dimension (`sizeof(f16[5])` is 32).
- before or after the body of an anonymous union, and of an anonymous struct inside one.
- after the body of a class template or of a specialization of one, where it may depend on a parameter.

A declaration as the condition of an `if`, a `while`, a `switch` or a `for`, the C++17 init-statement of an `if` and a
`switch`, and the range-based `for` over an array are lowered, with or without `alignas`
(`tests/diffcheck/kernel/condition_declarations.metal` compares their values with Apple's GPU). A parenthesised
declarator (`float(a)`) is read on a struct member and at file scope as well, and `float(a) + 1;` is an expression
statement.

mslc is stricter than Apple, each with a loud error:

- Sizes and offsets of 4 GiB or more (`struct T { S s[16]; }` of an `alignas(1 << 28)` struct): a SPIR-V offset and
  stride are 32 bits. Apple compiles it.
- `alignas(1 << 31)` and `alignas(-2147483647 - 1)`: the constant folder reports "overflows an int" or "not a power
  of 2" where Apple reads the value as an unsigned 32-bit constant and ignores it. Write `2147483648u`.
- `aligned` on a typedef or an enum below the alignment of its type (`typedef float __attribute__((aligned(2))) f2;`):
  Apple gives the type that alignment and puts a member of it at offset 2, which is not a SPIR-V buffer layout.
- A struct member that is an array of an aligned typedef or enum whose size is not a multiple of the alignment
  (`f16 a[5]`): Apple pads the array to 32 bytes with the elements 4 apart; mslc lays an array out by its stride alone.
- `aligned` where mslc does not read it: on a parameter, between an address space and the type
  (`constant __attribute__((aligned(16))) float g`), ahead of `typedef`, in a `using` alias, on a typedef in a function
  body, on an enum without enumerators, on the name of a typedef that defines a struct, and ahead of the `union`
  keyword of an anonymous union. Apple accepts each. An anonymous struct outside a union, a union with a declarator
  and a local struct are not lowered at all, with or without it.
- `alignof` of an enumerator of an aligned enum is its integer type's, 4 (Apple: the enum's), and so is `alignof` of
  an `auto` variable initialised from a value of an aligned typedef (Apple: the typedef's).
- Every GNU attribute but `aligned` and the six dropped names is refused, wherever a list is read. That includes a
  name Apple does not know, which Apple ignores with a warning, and names Apple accepts in some of these positions
  (`may_alias`, `annotate("x")` and `weak` on a struct; `unavailable` on a struct or a member). mslc cannot tell
  these apart from the few hundred names Apple knows and refuses or gives a meaning, so only the names measured
  to have no effect in every position are dropped. `packed` is refused too, where Apple ignores it on a variable or
  a typedef with a warning.
- Arguments of the dropped attributes, where Apple only warns and mslc refuses: `used` with an argument (`used(2)`),
  which Apple refuses on a file-scope constant only; and `visibility` with no argument or one that is not a string
  (`visibility`, `visibility()`, `visibility(1)`) after the closing brace of a struct, where Apple ignores it, and
  `visibility(1)` on a typedef.
- An attribute inside a type-id (`alignof(float __attribute__((aligned(16))))`): Apple accepts and ignores it.
- An unknown standard attribute (`struct [[frobnicate]] S`, `float a [[frobnicate]];`): Apple ignores it with a warning.
- A class template whose `alignas` depends on a parameter: two declarations of it are not compared with each other
  (a constant one is). Explicit and partial specializations of a forward-declared template are not tracked.
- An `alignas` operand, like every constant expression the parser folds, is folded in its own type (int, uint,
  long), so `alignas(1 << 31)`, `alignas(1u << 31)` and `alignas(1L << 32)` are accepted and ignored as in Apple.
  Refused where Apple accepts, in an `alignas` and in any other constant expression:
  - an unsigned result that wraps (`alignas(65536u * 65536u)`, which Apple reads as 0; `1u << 31 << 1`,
    `4294967295u + 1`, `0u - 1u`, `sizeof(int) - 5`, `-3u`, `~0u`), an unsigned operand beside a negative one
    (`-1 < 1u`, `-1 == 4294967295u`, `(1 << 31) + 0u`, `0 ? 1u : -1`), a ulong above INT64_MAX (`1UL << 63`) and a
    decimal literal from 2^63 up (`9223372036854775808`, which Apple wraps to the smallest long): unsigned wrapping
    is not modelled, so the folder refuses rather than hold a value Apple would not. What does not wrap folds with
    Apple's value: `1u < 2`, `-1 == 4294967295` (a long, so false), `-1L < 1u`;
  - a cast other than of a `sizeof` (`alignas(int(1u << 31))`, `alignas(short(-32768))`, `int(X)` of an enumerator);
  - `sizeof` of an expression (`sizeof(1u << 31)`), an enumerator that needs 64 bits (`enum E { X = 1L << 40 }`,
    or INT_MIN beside one past INT_MAX), and a shift as a template argument without parentheses (`T<1 << 31>`).
- `sizeof`/`alignof` of a call to a function template is typed for one template with no function beside it, whose
  parameters are concrete or exactly a type parameter by value. Refused with "not lowered" where Apple accepts:
  several templates of the name or a function beside it, a reference, pointer, `vec<T, N>` or class template instance
  parameter, a default argument, an `auto` result, an array or pointer argument (it decays), a scalar to a vector
  parameter (`tid<float4>(x)`), a member template (`m.f(x)`), an enumerator argument (`tid(e1)`), and a template
  named as anything the library's headers declare in `metal`, enums, enumerators and constants included (`length`,
  `normalize`, `move`, `vec`, `memory_order`; Apple chooses by
  overload or calls it ambiguous; the names are generated from the headers by `scripts/gen_stdlib_names.py`, and the
  `stdlib/names` test checks the file is current where Apple's toolchain is installed). Names of nested namespaces
  (`metal::raytracing::intersector`) do not compete, in Apple or here.
- `alignas(sizeof(N))` of a non-type template parameter is taken as depending on it, where clang reads the constant
  4: `template <int N> struct alignas(16) P; template <int N> struct alignas(sizeof(N)) P; template <int N> struct P
  {...};` is accepted, and Apple refuses it ("different alignment requirement (4 vs 16)"). An over-accept.
- A pointer to a specialization that is declared and not yet defined (`template <> struct P<float>;
  float f(device P<float> *p);`): refused as "declared and not defined"; Apple accepts it.
- A local `struct F;` (Apple makes it a new incomplete type), a local struct definition, and the compound literal
  `(struct F){...}`.
- `typedef A B[2];` and any other typedef of an array (`typedef float V[2];`): mslc refuses array typedefs outright.
- An array length written with `sizeof` or `alignof` of an expression waits for lowering only on a local: refused on
  a `constexpr` or `threadgroup` array, on an array whose first length is deduced (`float a[][sizeof(c)] = {...}`), in
  `array<T, sizeof(e)>` and in a template argument; Apple accepts them. (An array declared in a for-initialiser is
  not parsed at all.)
- Addresses in `sizeof`/`alignof`, refused where Apple accepts: `*&arr`, `(&arr)[0]`, `c ? &arr : &arr` and `*&p` (the
  pointee is an array or a pointer), `&(c ? x : y)`, `!&x`, `+&x`, `&x == &y`, `c ? &x : nullptr_t()`, an enum variable
  as the index (`(&x)[e]`), and anything past the first member through an address (`(&u)->t.b`, `(&t)->arr[1]`,
  `(&t)->v.x`). A conditional with a vector condition (`iv ? a : b`), of two matrices, of two null pointer constants
  or with an enum variable for an arm (`c ? e : e`, `c ? x : e`) is refused too; so are a shift of a vector and
  arithmetic on a bool vector.
- `sizeof`/`alignof` of an entry point's array parameter (`device float in[]`, a pointer in Apple, 8) and of anything
  reached from it (`in[0]`, `*in`): refused, since mslc binds the parameter as its element.
- `sizeof`/`alignof` of an `auto` local or `auto` reference whose initialiser may be a packed vector that is not typed
  without evaluating it: refused, since the value does not say whether it is packed. That is `auto s = pi << 1;` with
  `pi` a `packed_int3` (and `iv + (pi << 1)`, which Apple makes unpacked), a copy of such an auto, the result of a
  member function (`m.get()`), of one of several overloads when one returns a packed vector (`over(1.0f)`), of one of
  several templates when one returns `auto`, of a template passed such an argument (`same(pi << 1)`), of a template
  named as a library function, a sum of braced lists (`packed_float3{...} + packed_float3{...}`), and a const
  reference to a member of a member function's result (`m.get().p`).
- Auto forms mslc refuses outright: `auto &&r = x;`, a `const thread auto &` bound to a value (`pk + pk`) and
  `thread auto *p = &x;` (Apple accepts the last two).
- Accepted by mslc and refused by Apple, in values as well as in `sizeof`, older than this work: `t->a` on a struct
  value, `float3x3 * packed_float3`, a packed `auto` local bound to a `thread float3&`, `const int n[4] = {...};
  float b[n[3]];` (an element of a const array as a length), a scoped enumerator passed to a `float` parameter of a
  plain function (`plain(K::ka)`), and a reference with no address space (`const auto &r = pk;`, `const float &r = x;`;
  Apple: "reference type must have explicit address space qualifier").
- Template forward declarations in odd orders: a constant `alignas(16)` forward, then a dependent `alignas(N)` forward,
  then a plain definition is refused (Apple accepts); a plain definition followed by a dependent-`alignas` forward is
  accepted (Apple refuses it with "'alignas' must be specified on definition").
- A named `union U u;` local: mslc has no named unions at all.
- A range-based `for` over anything but an array whose length its declaration gives (a local, a constant, a member or
  an element of one, with any indexes): Apple also takes a braced list, any other array expression (`(n++, arr)`),
  and in a member function a member named without its object. One whose variable has the name of the array its
  range starts from (`for (float a : a)`), the C++20 `for (init; T a : range)`, a row of an array of arrays taken by
  reference (`for (thread auto &row : m)`, then `for (int e : row)`) and `thread auto &&x : a` are refused too;
  Apple accepts each.
- `if (device float *p = out)`: a pointer declared in a condition is a pointer value, which mslc does not lower.
- `S(s).a;` as an expression statement (a functional cast to a struct is not lowered), and a default member
  initialiser, with or without parentheses around the name (`float(a) = 1;` in a struct).
- `using B = struct Fwd;` works, also before `Fwd` is defined. Still refused: a struct defined in the alias
  (`using B = struct S {...};`), `class` and `union` there, a member or local alias of a struct that is not defined
  yet, a tag that shares the name of a function or constant declared before the alias or of a function template, a
  pointer to the alias before the struct is defined
  (`float h(device B *p);`), `typedef Fwd D;` of the tag before it is defined, and `using B = struct W<float>;` of
  a class template that is only declared.
- A pointer without an address space is refused with Apple's words wherever mslc reads it. A template is kept as
  tokens until it is instantiated, so in one that never is, only a `*` straight after a builtin type or one of the
  template's own type parameters is found (`T *p`, `T const *p`, `float *p`, as a field, a parameter, a local, a
  default argument, in `sizeof` and in an alias template). Not found there, and accepted where Apple refuses at
  the definition: a pointer to a struct or to a template instance (`F *p`, `Box<T> *p`), the second declarator of
  `T a, *p;`, and a member template's own parameter (`template <typename U> float h(U *p)` inside a class template).
  After any other name a `*` cannot be told from a product without reading the body, which needs the parameters
  bound. An over-accept.
- A `class` at file scope (`class C { public: float a; };`), an `enum` declared inside a function, or a class template
  as a member of a struct (`struct F; struct S { template <typename T> struct F {...}; };`): each is refused by name,
  and Apple accepts all three.

Two differences on references predate this work: `float &r = x;` in a function is accepted without the address space
Apple requires (also as the variable of a range-based `for`), and `alignas(8)` on a reference to a 16-aligned struct
is refused where Apple accepts it and gives `alignof` 8.

`alignas` or `aligned` on a logical SPIR-V `Function` or `Workgroup` variable emits no alignment decoration, since
logical addressing has none. It changes `alignof` and `sizeof` and the diagnostics only.

Apple's own compiler crashes (exit 139) when a kernel uses a struct whose forward declaration had an ignored
`alignas` (`struct alignas(1 << 30) Fwd; struct alignas(8) Fwd {...};`); the probe for that case has no kernel use.
It also crashes on a class template declared with `alignas(16)` and again with `alignas(0)` or an ignored value, so
those orders have no Apple answer; mslc applies the rules for a struct to them.

## packed (#505)

`__attribute__((packed))` (also `__packed__`) gives Apple's layout on a struct definition (after `struct`, after the
closing brace, on `typedef struct {...} __attribute__((packed)) T;`), on a class template and its specializations, and
on a field (after its name): every member starts at the next byte, a member's own `alignas` or `aligned` survives, the
struct's `aligned`/`alignas` pads its size, an unpacked struct inside a packed one keeps its inner layout, and
`sizeof`, `alignof` (also of a member) and array strides follow. `struct { char c; float a; }` packed is 5 bytes,
alignment 1.

In a buffer, a member that packed leaves where its SPIR-V type cannot be (an offset, or a struct alignment, that is
not a multiple of the type's alignment) is declared as bytes, and is read and written as bytes: a load takes the byte
array with `Aligned 1` and builds the value with one `OpBitcast` from a vector of bytes, a store does the reverse and
writes exactly the member's bytes. The direct form, a pointer of the member's type with `Aligned 1`, is not valid
SPIR-V: `spirv-val` refuses `OpLoad %uint %p Aligned 1` in every mode with "VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314
Memory accesses Aligned operand value 1 is too small, the largest scalar type is 4 bytes". An unpacked struct at an
unaligned offset is a second laid-out form of that struct with every such member as bytes. Capabilities: `Int8` and
`StorageBuffer8BitAccess` (what a `bool` or `uchar` in a buffer already needs), `Int16` or `Int64` only for a member
of that width. Members that sit at an offset their type allows keep their type, so an unpacked struct and its module
are unchanged. In thread and threadgroup memory a packed struct is a plain SPIR-V struct (logical memory has no layout,
and mslc lowers no pointer cast into it); only `sizeof` and `alignof` see packed there. Values were compared against
Apple's GPU in `tests/diffcheck/kernel/packed_layout.metal`; a member offset changed in the module makes that run fail.

mslc differs from Apple's GPU where Apple's own result is not the source's meaning; mslc reads and writes the member's
own bytes in each:

- A reference bound to an unaligned member (`device uint &r = b[i].a;`, `device I &s = n[i].i;`). Apple accepts it with
  `-Waddress-of-packed-member`, and its GPU then reads and stores through `r` at the address rounded down to a multiple
  of 4 (for `struct packed { uchar c; uint a; }`, `r = v` on element 0 overwrote bytes 0 to 3, so `c` too;
  `const device uint &r = in[i].a; o[i] = r + 1u;` reads there as well; elements whose member happens to sit at a
  multiple of 4 are right, and the same access by value is right). mslc lowers the reference because it keeps the
  address of the bytes inside the function; `&b[i].a` stays refused, as the address of any member is.
- Seen in two independent reviews and re-run on Apple's GPU in the second, each against a twin kernel without the
  construct: a
  32-byte vector (`long3`, `ulong3`, `ulong4`) at an unaligned offset, where Apple also overwrites or zeroes the
  neighbouring padding byte (`ulong2` matches); elements of an `array<uint, 3>` member of a packed struct, where Apple
  differs from its own `uint a[3]` twin (0x01000020 against 0x20); and a dynamic index into a program-scope
  `constant P table[3]` of an odd-sized packed struct, where Apple returns unrelated values.

mslc is stricter than Apple, each with a loud error:

- An unaligned member that is a matrix, a pointer or an atomic (`struct packed { char c; float2x2 m; }`, and an
  `atomic_uint` in a packed struct with no alignment of its own, since that struct may start at any byte;
  `packed, aligned(4)` with the atomic at offset 0 is lowered).
- A copy straight from one buffer to another between the two laid-out forms of a struct that has a `packed_floatN`
  member (`struct T { uchar c; packed_float3 pf; }` in a buffer of `T` and as a member of a packed struct:
  `a[i].t = t[i];`): "an array is used where an array of another length or element type is expected". Copy through a
  local (`T x = a[i].t; t[i] = x;`).
- An unaligned `array<T, N>` member used as one value (`array<uint, 2> x = b[i].a;`); its elements are lowered.
- The address of an unaligned member (`&b[i].a` as an argument or a pointer's initialiser): `&b[i].m` is not lowered
  for any member.
- `packed` on a forward declaration (`struct __attribute__((packed)) Fwd;`, which Apple's plain definition inherits),
  on an anonymous union (`union __attribute__((packed)) {...}`; `packed` on the struct around it is lowered), on a
  struct declared inside another struct, after the closing brace of a class template, before a field's type
  (`__attribute__((packed)) float a;`), spelled `[[gnu::packed]]`, and on an enum (Apple: `sizeof` 1).
- `typedef P __attribute__((packed)) PT;` (Apple ignores the attribute with a warning).
- `#pragma pack(N)`, `#pragma pack(push, N)` and `_Pragma("pack(N)")`, with N a number or a macro (`#define AL 1`,
  `#pragma pack(push, AL)`; Apple expands it): Apple packs the structs that follow (`sizeof` 5 for
  `{ char c; float a; }`); mslc keeps no pack state and refuses the pragma instead of dropping it. Only `pack()`,
  `pack(push)`, `pack(pop)` and `pack(show)` are accepted, since they set no alignment; a label
  (`pack(push, name)`, `pack(pop, name)`) is refused with the rest, which Apple accepts. Write
  `__attribute__((packed))`.

## A sample offset that is computed

A sample or sample_compare on a `texture2d` or `depth2d` with an `int2` offset that is not written as literals (a loop variable, a buffer value) moves the coordinate by the offset divided by the size of the level, because Vulkan takes a constant offset only. The level is the one named by `level(...)` and level 0 for the derivative, bias and gradient forms, so on a texture with several levels, a sample that reads a coarser level is offset too far by the ratio of the sizes. A texture of one level, such as a shadow map, is exact. Other texture kinds still refuse a computed offset.
