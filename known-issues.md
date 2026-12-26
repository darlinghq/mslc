# Known issues

## Coherent device memory: what a host needs, and what is not lowered (cristim/mslc#563)

- A source that spells `coherent` on a device pointer or `memory_coherence_device` on a texture compiles to a
  module of the Vulkan memory model: the whole module is made device coherent, which is stronger than Metal asks
  and slower. The host needs the `vulkanMemoryModel` and `vulkanMemoryModelDeviceScope` features (both
  mandatory in Vulkan 1.3; indium enables the features a device reports).
- No run on one GPU proves the decoration: a GPU may behave coherently without it, and passing a test there
  says nothing about another. The probes check the module's text and `spirv-val` only, and `spirv-val` accepts
  an access that lacks the flags.
- A device-coherent `access::read` or `access::sample` texture has `read()` only. It is read with
  `OpImageFetch`, which cannot be `MakeTexelVisible`; the fetch is `NonPrivateTexel`, so a barrier or
  fence with `MakeVisible` orders it after a write. SPIR-V does not promise that it sees that write, because the
  write goes through another descriptor; it has no stronger form of the fetch. `coherent` written on a texture is refused.
- A library compile refuses coherence, since linked modules share one memory model and a library cannot know
  its caller's.
- Under the Vulkan memory model a data race is undefined behaviour to the driver's compiler, so a racy shader in
  such a module may behave differently.
- A pointer read through a plain pointer member of a coherent struct is treated as coherent when a plain local
  reference is bound to what it points at, and is refused.
- `coherent(threadgroup)` is accepted on a pointer of any address space. A source that names a type `coherent`
  cannot also use the qualifier. Whether `is_floating_point_v<T>` and the other one-type predicates hold for a
  `T` that carries `coherent` is not measured; mslc ignores the qualifier there.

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
- Capabilities: Int64 whenever load or store is used (the stride and origin are `ulong`), GroupNonUniform when
  a kernel reaches a `simdgroup_load` or `simdgroup_store` (to read `SubgroupSize`), Float16 for a half matrix, and GLSL.std.450 `Fma`. No `SPV_KHR_cooperative_matrix`: lavapipe has no f32 shape, a device need not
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
- `simdgroup_matrix<T, 8, 8>` with T or a size that is not written out (`typedef float real;`, a template
  parameter, a named constant): the template-id is resolved from its tokens.
- `simdgroup_load` and `simdgroup_store` take a threadgroup local array or a `[[threadgroup(n)]]` argument, whole or
  from an element (`tg + 8`, `&tg[8]`, #517). A threadgroup array of matrices is refused.
- A matrix reached by a computed index, `simdgroup_load(m[i + 1], a)`: the argument would be evaluated twice to
  choose the overload. `m[i]`, `m[2]`, `s.m`, `s.more[i]` and `ss[1].more[i]` work; an element of an array of
  vectors does not bind a reference among overloads either.
- A function of the file's own named like a library one beside `using namespace metal`
  (`void simdgroup_load(thread simdgroup_float8x8&, device int*)`): the call is ambiguous here, and Apple overloads
  across the two. A matrix argument that is a call of a template, `simdgroup_store(twice(m), o)`, hits the
  argument-dependent lookup refusal.
- `using metal::simdgroup_matrix;` and then the unqualified template-id.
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

## Constructors: what is not lowered (#558)

A struct's constructors are one overload set, ranked as overloaded functions are. Refused with a diagnostic:

- A copy constructor beside another constructor that does anything, and a deleted copy constructor: a copy does
  not run a declared copy constructor everywhere yet (#559).
- A braced list that has no type or variable name in front of it (`return {a, b};`, `f({a, b})`, `x = {a, b};`,
  an array element or member `{a, b}`), and one with a nested bare list.
- A delegating constructor template.
- A member initialiser list of more than one value, or with a designator or an empty nested list, that names the
  member being initialised or uses the whole object (`a{x, a[0] + 1u}`): assign that element in the constructor's body (#564).
- `a{x}` copying an `array<T, N>`, `f{9u}` for an enum class, `a{x, 2u}` for a `K a[2]` by implicit conversion,
  `b{a2, 3.0f}` for a `float3`, and `p()` on an aggregate (#564).
- Not refused: a local `P p = {x, p.a};` still silently reads the old value of `p.a`.
- `S<T>(..)` and `S<T>{..}` as a delegating initialiser in a class template; write `S(..)` or `S{..}`.
- `sizeof(S(1u))` of a struct with several constructors; write `sizeof(S)`.
- A delegating or other constructor call that would run in threadgroup memory: `threadgroup S s;` and an array of
  it, where `S` or a member has a default constructor that runs. Master compiled `threadgroup B t;`, where only
  a member of `B` has one, and ran nothing.
- Default initialisation of a struct with a union beside a member that has such a constructor.
- `S s{..}` of an aggregate whose only constructors are `= default` and `= delete`: a deleted one can be chosen
  for the braces, which C++ does not do.
- A file-scope constant or constant array of a struct that, or a member of which, has a constructor that does
  anything, however the initialiser is written. Master filled a braced one member by member, which was right
  only where the constructor did the same, as `S(uint x) : a(x) {}` does. It is refused even when the constant
  is never used, which master compiled.
- In a function template above the struct, `T b(x)`, `T b = {x}`, `T(x)` and `T()`: only `T b;` and `T b{}` run the
  constructor there.
- A copy, `S b(a)`, `S b{a}` or `S(a)`, of a struct a member of which declares a copy constructor; and one a
  constructor template taking `U &` would win. Master compiled `H(V q) : v(q)` with a member of `V` declaring one,
  and `H(thread const V &p) : v(p)` where `V` has `template <typename U> V(thread U &a)`.
- A copy of a struct with a declared copy constructor from a conditional with one temporary arm and one that
  is not. Master compiled it and ran the copy constructor for either arm.

A return runs a declared copy constructor unless it names a temporary, or a local that every return in the
local's scope names (C++17 permits both; clang++ copies some of those locals, as where an inner one hides the name).
The return of an entry point runs none. Refused, of a struct with a declared copy constructor: returning a
parameter passed by value (`Q id(Q x) { return x; }`, which master compiled, right only where the argument was a
temporary), returning from an `auto` function, and returning, other than as above, a struct a member of which
declares one.

A variable initialised with `=` (also `auto`, in a for header, among several declarators and the variable of a
range-based for) runs a declared copy constructor as C++ does. Of #559, these copies run no constructor and are
refused where the source is not a temporary, for a struct that declares one or has a member that does:

- an argument or a default argument passed by value;
- an element or member of a braced list, `T a[2] = {x, x}` and `H h = {x}`, and a copy of a whole array;
- a member initialiser of a member with no constructor of its own, and any copy of a struct a member of which
  declares the constructor;
- a conditional with one temporary arm.

Master compiled these and ran nothing, so `uint f(T x)` called as `f(a)` is refused even where the constructor
only copies. Still wrong, as on master: a constructor template taking `U &` is not run by `T b = a;`, an argument
or a return.

Accepted where Apple refuses: `S s = {};` with an `explicit` default constructor that has an empty body.

## Found while lowering simdgroup_matrix, not fixed (#477)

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

A scalar `ushort` built-in input is a 16-bit value in the module and declares `Int16`, so a device without
`shaderInt16` rejects the shader. This holds for an unused one too, except a compute id (`thread_position_in_grid`).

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
and `quad_shuffle_xor` take a lane that is not a literal. In a branch that only some threads of the quad take, the scans
skip the others, on Apple too. The exception there is `quad_prefix_exclusive_sum` of a float that the kernel already
called with the same value before the branch: Apple gives the sign of zero of that first call, over the whole quad
(measured in a macOS 26 virtual machine; an int scan is not affected). mslc scans the active threads.

The Vulkan features they need:

- Rotates, fills, `quad_shuffle*`, `quad_broadcast_first` and the non-literal lanes: `GroupNonUniformShuffle` only.
  They compute the source lane from `SubgroupLocalInvocationId` (and `SubgroupSize` for the simdgroup forms) and
  shuffle, so `GroupNonUniformRotateKHR` (`VK_KHR_shader_subgroup_rotate`) is not used. The two builtins are in
  the interface of each entry point that reaches a read of them. A constant modulo other than 2, 4, 8, 16 or 32 (2 or 4 for a quad) is refused
  (6.10.2, 6.10.3), after its conversion to `ushort`. Only a scalar constant is checked: a value known only at run time,
  an element of a constant array, a component of a constant vector, a `constexpr` function call and a member of a
  `const` struct are not, and have to be one of them.
- `quad_sum` and the other quad reductions: `GroupNonUniformClustered` (a clustered reduction of size 4).
- `quad_prefix_*`: a shuffle per lane of the quad, combined in lane order over the active lanes; the exclusive form's first lane is the identity: 0 or 1, and -0.0 for a float
  sum, as on Apple (`quad_ops.metal` compares signed zeros).
- `quad_all`, `quad_any`, `quad_is_first`, `quad_ballot`, `quad_active_threads_mask`: `GroupNonUniformBallot`.

The quad functions take `long` and `ulong` too (6.10.3); the simdgroup ones do not (6.10.2). A 64-bit operand of a group
instruction needs `shaderSubgroupExtendedTypes`, which a host would have to enable, so a shuffle, broadcast or swap
moves the two 32-bit halves separately (a literal lane included, without the Quad instructions), and `quad_sum`,
`quad_product`, `quad_min`, `quad_max` and the bit reductions combine the four shuffled lanes over the active ones, as
the scans do. They need `shaderInt64` and `GroupNonUniformShuffle`, and Ballot for the reductions and scans.
`tests/diffcheck/kernel/quad_ops_long.metal` holds the values; it has not been compared with Apple's GPU:
the Metal 4.0 compiler refuses `quad_shuffle` of a `ulong`, although the specification (4.1, 6.10.3) allows it.

The quad base, `lane & ~3`, is 0 in a subgroup of four lanes (lavapipe on some hosts), so no value test there can show a
wrong one; the probe `quad_shuffle_quad_base` pins it.

`tests/diffcheck/kernel/quad_ops.metal` matched an Apple GPU on a quad of four threads (integers, floats of exact
values, `short`, `uint2`), including the vote masks (`ushort(quad_ballot(..))` compiles on both) and scans, reductions,
votes and broadcasts under divergent control flow, where the scans and reductions skip the inactive lanes.
`tests/diffcheck/kernel/simd_rotate_fill.metal` writes whether each simdgroup result equals the formula in terms of
`simd_shuffle` for the group's own size (32 on Apple, the device's under lavapipe, 4 here), and both write 1. Not
compared: the shuffles, rotates and fills that read a lane that is inactive (Apple and Vulkan both leave that
undefined) and the float quad scans' rounding (the adds run in lane order, which Apple's may not).

`quad_is_helper_thread` and `simd_is_helper_thread` lower to `OpIsHelperInvocationEXT` in a fragment function (needing no
subgroup capability) and constant `false` in vertex and kernel functions, matching Apple
(`tests/diffcheck/graphics/quad_is_helper_thread.metal`, `simd_is_helper_thread.metal`, `discard_fragment.metal`,
`tests/diffcheck/kernel/quad_is_helper_thread_compute.metal`).

`discard_fragment()` lowers to `OpDemoteToHelperInvocation`: the fragment runs on as a helper and its later stores and atomics
have no effect. Vulkan leaves the value an atomic returns to a helper undefined, so a loop that only an atomic result can end
(a compare-exchange retry loop) may not terminate if it runs after `discard_fragment()`; what Apple returns there is not measured.
A loop whose only exit was the discard does not exit. A helper function that runs off its end after a discard returns
zero.

`simd_vote` and `quad_vote` are lowered as enum-like tags over `ulong` and `ushort` (`.all()` and `.any()` follow Apple's
measured values, `tests/diffcheck/kernel/simd_quad_vote.metal`). `mslc` accepts some conversions Apple rejects (`ulong(quad_vote)`,
`uint(simd_vote)`, `==` between votes).
`thread auto& r = vote;` is refused as an auto reference to an enum.

## Texture atomics

`atomic_fetch_add/sub/and/or/xor/min/max`, `atomic_exchange`, `atomic_compare_exchange_weak`, `atomic_load` and
`atomic_store` lower on an `access::read_write` texture of `int` or `uint` (texture1d, texture1d_array, texture2d,
texture2d_array, texture3d, texture_buffer, texturecube and texturecube_array; not a depth or multisampled kind), as
OpImageTexelPointer and an OpAtomic* on the first channel. The cube kinds are Metal 4 (MSL 6.13 line 11303): they take
`(coord, face [, array])` and address layer `face + 6 * array`; an older Apple compiler reports no such member, and
their values have not been compared with Apple's GPU. Metal takes the value first in
`atomic_store(value, coordinate [, layer])`, takes no memory order, and rejects a signed coordinate.
They return `(old, 0, 0, 1)` and `compare_exchange_weak` keeps the other three channels of `expected`; both matched
Apple on a `texture_buffer`.

- Vulkan wants the image of an atomic to be R32ui or R32i, so a texture an atomic is called on is declared with that
  format (the other textures stay `Unknown`) and its reflection entry has `"storage_format": "R32ui"` or `"R32i"`. The
  host has to bind a view of that format; Apple takes whatever format the texture has.
- Vulkan wants the image view an unnormalized sampler reads to have a single level, so a texture parameter of the entry
  point that the entry point samples through a `coord::pixel` constexpr sampler has `"pixel_sampled": true` in its
  reflection entry, and the host binds a view of its first level and layer (Metal reads level 0 through such a sampler).
  Not marked: a texture sampled that way inside a helper function, an element of a texture array, and a texture of an
  argument buffer; those are bound with all their levels.
- A texture handed to a helper function keeps the format, however it is named (by name, `&t`, `*p`, an alias, a member
  of a struct of texture pointers, a helper that returns it), through template, member and nested helpers. Which
  textures need it is found by emitting: only an atomic in a function the entry point reaches counts, and a helper is
  emitted once per set of formats it is given. Refused: an atomic on a texture reached through an argument buffer, on an
  element of a texture array, or in an exported helper, and an atomic texture passed to an imported helper. These hold for an atomic in
  unreachable code of the helper too.
- Values were compared against Apple's GPU on lavapipe for `texture_buffer` (`--grid 1`) and `texture2d`
  (`tests/diffcheck/kernel/texture_atomic_assign_order.metal`, `--grid 16`); `diffcheck` seeds a one-component
  R32 image (`uint1`/`int1`, with `MTLTextureUsageShaderAtomic` on Apple) for any writable texture declared `R32ui`
  or `R32i`. Coordinate and layer arguments of 1D, 3D and array texture atomics are checked by `spirv-val` and the
  disassembly, not by values. Several threads that compare-exchange one texel race, and Apple's lockstep order is
  not reproduced.
- A texture of 16-bit or 64-bit elements has no atomics in Apple's library either.
- Metal 4.1's `(int coord [, array], int offset, ...)` atomics lower on texture2d, texture2d_array and texture3d (MSL
  6.13 lines 11391 to 11399): the offset is added to the coordinate, a literal one outside -8 to 7 is refused, and the
  sum is not clamped, since an atomic takes no sampler. What Apple does outside the texture has not been probed.

## read with a sampler (Metal 4.1)

`read(sampler, int coord [, face] [, array] [, offset] [, lod])` lowers as a fetch of `coord + offset` clamped to the
edge of the level read (the face, array index and lod are not clamped). Refused: a sampler that is not a `constexpr`
one with every address mode `clamp_to_edge`, since the text does not say what another mode does and a sampler
argument's mode is the host's; multisampled textures; `sparse_read` and `block_read`. Not compared with Apple's GPU.
The coordinate is the int vector the signature names, or an integer scalar of 16 bits or more on 1D, 1D array and texture_buffer. A scalar
offset (`read(s, c, 0, 0u)`) is refused: whether Apple converts it to the `int2` of the signature is not probed (MS-10).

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
A pointer to a whole variable (`&x`: scalar, vector, matrix or struct) is a local or a helper argument too, reached
as `*p`, `p[0]` or `p->m`. A helper takes a thread or threadgroup pointer as the array or variable plus an int
offset, and is emitted once per array length and threadgroup variable (#517). `&s.m` given to a `thread` pointer
parameter is copied in and out, and refused where another argument reaches `s` or the member or `s` is const.
A pointer parameter of a kernel or helper is a variable: it can be assigned, stepped and stepped in `*p++`. Given a
thread or threadgroup array, it moves within that array only. `p - q` of two pointers to one type is a `ptrdiff_t`,
on buffer pointers and into one local or file-scope constant array. A `constant T*` parameter and a
`constant T*` local take a one-dimensional file-scope constant array, `&t[i]` or `t + n`. Not lowered, though
Apple accepts them: a row of a 2D constant array, a member array or `&` of a scalar at file scope as a pointer,
a conditional of a constant array and a buffer, `t == p` of a constant array and a buffer pointer, a difference of
two helper parameters given one array, `*t` and `*(t + n)` on an array name where no pointer local is declared,
`const auto *q` without an address space, `sizeof(q - p)` of a pointer local, and a call with a constant array name
that overload resolution has to choose for.
Among overloads, an atomic member passed to an atomic reference parameter (`f(c->n)`, `f(c->lanes[i])`) is
refused.
A `const thread T&` parameter beside one that can write a `thread T` is a pointer (#574), but a member or an element
given to it is still copied, so it does not see a write made through the other parameter (`f(c.n, &c.n)` gives 1,
C++ 2).
Not lowered, though Apple accepts them: an uninitialised thread/threadgroup pointer local, a pointer to a member or
2D row kept in a local, `&s.m` of a threadgroup struct as a helper argument, a thread pointer local given to a member
function or a function template, indexing, stepping or reassigning a pointer to a single variable, reassigning or
selecting between two different local arrays or variables, returning or storing a pointer local in a struct, a `thread`/`threadgroup` pointer into a `metal::array`,
an array of pointers, a pointer to a pointer, a
null thread or threadgroup pointer, a `bool` pointee on a buffer pointer. A conditional of two buffer pointers runs only the chosen arm when
either has a side effect or a load that could fault, and selects between them otherwise. The value of an assignment to a
thread or threadgroup pointer local (`if ((p = a))`, `q = p = a`, `(p = a)[1]`) is not lowered either: C++ gives the pointer, which is true
in a condition, and mslc refuses it. Assign it in a statement of its own (#549).

## Pointer members of buffer structs (#519)

A `device` or `constant` pointer member to a scalar, vector, matrix, struct or atomic is followed through the address
held in memory: `s.p[i]`, `*s.p`, `n->next->value`, `s.p[i].m`, `(*s.p).m`, self-referential and mutually recursive
structs. It is also a pointer value wherever a pointer local is: a pointer local's initialiser or new value, a helper's
pointer argument, `d.p = s.p`, `&s.p[i]`, `s.p + n` and comparisons. A pointer to a struct is held as a `ulong` in the
SPIR-V struct and converted where it is used; its layout and reflection are those of any pointer member.

Not lowered, though Apple accepts them: a pointer member to an argument buffer (textures, samplers or `[[id]]`
members), `s.p++`, `s.p += n` (assign `d.p = s.p + n`), a pointer member as an integer,
a pointer to a pointer, an array of pointers, a `thread` or `threadgroup` pointer member, and a reference bound
behind a pointer member (`device Node& c = *n->l`). A struct with a pointer member is copied only whole from one
buffer place to another (`d[i] = s[i]`, `*a->next = *b->next`): a local, a by-value argument or a return of one is
refused, and so is a buffer struct that nests one or holds an array of them. Values are checked by disassembly only, since
diffcheck cannot put a buffer's address in memory.
## Null pointers (#546)

A `device` or `constant` pointer is a 64-bit address and the null pointer is address 0. As a condition (`if`, `while`,
`for`, `?:`, `!`, `&&`, `||`, `bool(p)`, `bool b = p`) and against `nullptr` or a literal 0 by `==` and `!=` it
compares the address with 0. `nullptr` or 0 is taken by a pointer local, a pointer member, a helper's pointer argument
and a conditional beside a pointer. Thread and threadgroup pointers, arrays and `&x` are true.

The host has to write address 0 for an unbound buffer, or the test is true or reads a stale address. That includes an
entry point argument whose `[[function_constant]]` is false: mslc keeps its member of the address block and does not
force it to 0. On Apple (Metal 4.0) an unbound buffer tests as null, in every form above and as the address of a
reference argument.

Not lowered, though C++ accepts them: a null thread or threadgroup pointer; `nullptr` to a function template, or as a
pointer returned by a helper (no helper returns a pointer); a default member initialiser or a braced local struct with
a pointer member; `b = p`, a pointer returned or passed as a `bool`; `&x` of a reference, a builtin argument or a member
of a buffer struct as a condition; `(p = q)` on a device pointer and `(i++, p)` as conditions; a literal 0, or a
pointer beside a `bool` parameter, choosing among overloads; the form `thread uint *p(a)`. `NULL` is not declared, as with Apple's compiler.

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
a bool, atomic or matrix pointee, a cast to `void*` or to a reference (`(device S&)*p`), `reinterpret_cast` to
anything but a device or constant pointer, and `const_cast<device T*>(p)`. Apple refuses a cast between address spaces and
from a float; so does mslc.

A cast to an atomic pointer (`(device atomic_uint*)&s.n`, also `threadgroup`) is lowered as the pointer argument of an
atomic function only, over `&place` or a device pointer expression, and there a device one can also be indexed or
stepped (`&((device atomic_uint*)p)[i]`, `(device atomic_uint*)p + i`;
`tests/diffcheck/kernel/atomic_cast_indexed.metal`). Kept in a local or passed to a helper, which Apple accepts, it
is refused, and so is a `threadgroup` one indexed or stepped.

## Assignment sequencing follows C++17

The right operand of `=` and of the compound operators is evaluated before the left (what Apple does), when either side
has a call of a program function, an atomic (free or a texture method), `++`, `--` or a nested assignment: `*p++ = *p`, `q[0] = *q++`,
`*r++ += *r`, `base[bump(c)] = bump(c)`, `v[0].yz += (v--)->xw` and `r[... t.atomic_fetch_add ...] = t.atomic_fetch_add(...)`
match Apple by value (`tests/diffcheck/kernel/pointer_local_order*.metal`, `tests/diffcheck/kernel/texture_atomic_assign_order.metal`).
An assignment without such a side effect keeps its operand order, which nothing can observe. The value of an assignment to an element is read from the address the store used.
## Device atomic_float add needs VK_EXT_shader_atomic_float

`device atomic_float*` lowers: load, store, exchange, compare_exchange_weak (on the float's bits, as Metal's
memcpy comparison), `fetch_add` (`OpAtomicFAddEXT`, capability `AtomicFloat32AddEXT`, extension
`SPV_EXT_shader_atomic_float_add`) and `fetch_sub` (the add of the negated value). A module that uses them
needs `shaderBufferFloat32Atomics` and `shaderBufferFloat32AtomicAdd`; a consumer (indium) must enable the
extension and those features, and diffcheck's vkhost enables them where the device has them. Refused: an
`atomic_float` struct member, and min, max, and, or and xor, which Apple does not declare for it.

A `threadgroup atomic_float` (variable, array, `[[threadgroup(n)]]` argument, helper pointer or reference) is its
bits in a uint, and `fetch_add` and `fetch_sub` (Metal 4.1, 6.16.4.5) are compare-exchange loops, so it needs no
float atomic feature (#524). The loop compares bits, so it ends for a NaN too; which NaN a sum of NaNs holds is the
device's. `atomic_load_explicit` and `atomic_store_explicit` on it are refused: 6.16.4.1 and 6.16.4.2 support
`atomic_float` only in device memory. A Mac probe of whether Apple accepts them at `-std=metal4.1` is open.

`atomic_compare_exchange_weak_explicit` on an `atomic_float` compares bits, as C++ does: `+0` does not equal `-0`, and
a NaN equals the same NaN. An Apple M2 on macOS 27 does this (`tests/diffcheck/kernel/atomic_float_compare.metal`
compares every pair of special values). An earlier measurement on other Apple hardware or OS saw success reported
for an unordered float equality with the memory unchanged; that is not copied.

## atomic_thread_fence (#494)

`atomic_thread_fence(flags, order, scope)` lowers to `OpMemoryBarrier` over the memory the flags name, with Acquire,
Release or AcquireRelease as the order says (Metal 4.1), and AcquireRelease for `memory_order_seq_cst` (Vulkan
disallows SequentiallyConsistent). `memory_order_relaxed`, `mem_none` and `thread_scope_thread` order nothing and
emit nothing. A scope held in a variable is refused; flags in a variable are taken as described below. `mem_threadgroup_imageblock` and `mem_object_data` are accepted by the fence and by both
barriers and add no memory semantics, because a kernel has no such memory.

The fence is accepted at any `-std`, where Apple declares it only from Metal 3.2 (mslc does not model the language
version). A `constant memory_order` variable as the order and `atomic_thread_fence` as an arm of a `?:` are refused;
Apple takes the first.

`mem_flags` is a scoped enum with `|`, so it can be held in a constant, a local, a parameter or a member. A constant is
folded. Vulkan takes constant memory semantics, so for a value held at run time a barrier, a fence or an atomic orders
every memory `mem_flags` can name (buffers, threadgroup memory and textures), and a `threadgroup_barrier` without a
scope argument has Device scope: stronger than asked, never weaker. Casts between `mem_flags` and another type are
refused, since the specification gives the flags no values. For the same reason nothing an entry point takes or returns holds a `mem_flags` (buffers,
threadgroup pointers, stage inputs and outputs, member pointers included), nor does the pointee of a pointer cast.

Still refused with `mem_flags`: `auto f = ...`, a non-type template parameter of the type, deducing a type
parameter from one, choosing among overloads by it, `|=` (write `f = f | g`), `&` and `~`.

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

`popcount`, `clz`, `ctz` (64-bit too), `reverse_bits`, `extract_bits` and `insert_bits` lower on every width (`tests/diffcheck/kernel/bit_builtins*.metal` agree with an Apple GPU on edge inputs). Vulkan takes the underlying instructions on 32-bit operands only, so a narrow value is widened and a 64-bit one split into words or shifted and masked. `abs` of an unsigned integer is the identity. Out-of-range `extract_bits`/`insert_bits` fields (offset + width past the type) are undefined in Metal and were not compared. On the Apple GPU a signed `extract_bits` with a literal zero width returned garbage in one run, against the spec's zero; mslc returns zero, so a diffcheck mismatch there is Apple's. `hadd`, `rhadd`, `mulhi` and `madhi` lower on every width too (`tests/diffcheck/kernel/mulhi_hadd*.metal` agree with an Apple GPU); a 64-bit `mulhi` is built from 32-bit extended multiplies. `rotate` and `madsat` lower on every width as well (`tests/diffcheck/kernel/rotate_madsat*.metal`, same Apple GPU agreement). `mul24`/`mad24` lower on 32-bit operands and on 8 and 16-bit scalars, which Apple promotes to int (the result is an int; `tests/diffcheck/kernel/mul24_mad24.metal` agrees with Apple). Narrow vectors have no overload on Apple and are refused, and 64-bit is ambiguous there too. `interleave` and `deinterleave` lower for the three listed pairs (`tests/diffcheck/kernel/interleave_deinterleave.metal`, to be compared on an Apple GPU). `interleave` takes two values of one type and converts neither, so `interleave(x, 5)` or a `ushort` beside a `uchar` is refused, though C++ ranking would resolve a call where only one argument has a listed type. `using metal::interleave;` and `using metal::deinterleave;` are refused, because `src/stdlib_names.inc` is generated from headers that predate Metal 4.1. `__METAL_VERSION__` is 400, so a file's own function of either name is called instead of the builtin, with no ambiguity check.

The new probes pin the instruction, not values. A `tools/diffcheck` run against the Apple GPU agreed to
about 1e-7 absolute, but the oracle's `sinh` (lavapipe; Vulkan only requires the precision of the defining formula, so another driver can show the same cancellation) is not accurate near zero (`sinh(0)` came back as
-3e-8, tens of ULP off at 0.03), so the ULP bound the table lists (4) cannot be met by that oracle.

`ilogb`, `divide` (also `fast::` and `precise::`), the alternative operator tokens (`not`, `and`, `or`, `xor`,
`bitand`, `bitor`, `compl`, `not_eq`, `and_eq`, `or_eq`, `xor_eq`: `not(x)` is `!x`, not a function) and the unorm10a2
and unorm565 pack and unpack functions now lower, each agreeing with an Apple GPU in `tests/diffcheck/kernel`
(`ilogb`, `divide`, `pack_unorm10a2_565`). `ilogb` of a zero and a NaN is INT_MIN and of an
infinity INT_MAX, and a float denormal has its true exponent, as `frexp` of one does its true parts (Apple M2,
macOS 27; comparisons and arithmetic may still flush a denormal). `divide` is an exact `OpFDiv` where Apple's is the fast quotient, which differs by
a unit in the last place and is undefined for an infinity or a huge operand, so diffcheck holds it to 3 ULP and the
kernel compares the moderate and wide profiles only. The `unpack_unorm565_*` functions multiply by 1 / max as Apple
does, one ULP away from the correctly rounded quotient that most unpack functions give. `pack_*_to_snorm10a2` and
`unpack_snorm10a2_*` (Metal 4) lower too, with the same component order and the most negative field value unpacking
to -1. A NaN packs as the most negative value, -511 or -1 in the 2-bit field, as measured on an Apple GPU (from a
buffer and from a constant table, in safe and fast math; the specification gives no rule for it), where
`pack_float_to_snorm4x8`, `unorm4x8`, `snorm2x16` and `unorm10a2` give 0; the other packs were not measured with a
NaN. Unpack multiplies by 1 / max, measured for `unpack_snorm10a2_to_float` (146 gives
0x3e924924); the half result is converted from that float and agrees where measured (146 gives 0x3492, -500 gives
0xbbd4), though every half would be the same with a division.

The pack functions round the exact product `f * max`, except `pack_float_to_unorm565`, which rounds the float product.
Both are measured on Apple's GPU, for each function and field width, on inputs where the two differ (for a half they
differ only in 16-bit fields). `pack_*_to_snorm10a2` rounds the float product: its NaN result (the most negative value of each field) is measured,
its rounding near a tie is not. Stores to pixel data types round the exact product, measured for 2, 8, 10 and 16-bit fields.

Gaps left in these: `constexpr int c =
ilogb(8.0f)` and `constexpr float c = divide(..)` are accepted, where Apple rejects them as not constant expressions.
`sizeof(pack_*(..))` is refused, though Apple accepts it. `fast::ilogb` and `precise::ilogb` lower like `ilogb`, converting a scalar to float as the other fast and
precise functions do. A helper named `divide`,
`ilogb` or one of the field-pack functions is refused only for a call that also matches the library overload.

That call-time check is not Apple's overload ranking, which it does not model. It accepts silently where Apple reports an
ambiguous call: `uint divide(uint, uint)` called as `divide(1, 2)` and `uint ilogb(uint)` called as `ilogb(1)` call the helper,
because the check ranks int to uint above int to float. It refuses loudly where Apple resolves to one overload: a helper
`float divide(float, float)` called with half arguments, a template helper `T divide(T, T)`, `int ilogb(float)` called with
half, `int ilogb(int)` called with a float, a template `ilogb`, a helper `uint unpack_unorm*(uint2)` called with a scalar
`7u`, a helper `uint pack_*(uint2)` called with a `float4` or `half3`.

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

## Kernel grid and threadgroup sizes under a non-uniform dispatch (#509)

`[[threads_per_grid]]` is `NumWorkgroups` times the threadgroup size, lowered to the grid size instead when the module
was built with `--mask-grid-size`, the kernel has grid size constants and the host set them. Without them (option off,
or a barrier anywhere in the kernel or a helper function of the source) a grid that is not a multiple of the
threadgroup size reads rounded up to whole threadgroups. indium refuses such a dispatch of a kernel without the
constants; another host must do the same. `[[threads_per_threadgroup]]` is the dispatch size in every threadgroup, so
it equals `[[dispatch_threads_per_threadgroup]]`; on Apple it is smaller in a partial threadgroup. diffcheck dispatches
whole threadgroups, so no test compares either case with Apple.

`[[grid_origin]]` and `[[grid_size]]` (MSL 5.2.3.6) read the region set with `setStageInRegion:`, with or without a
stage input (darlinghq/indium#79). indium passes the region to its metallib translations through specialization
constants; a module with its own reflection, as mslc's, has no field for them. The region is not passed to mslc's
modules yet, so mslc rejects both attributes.

`[[thread_execution_width]]` is accepted in a fragment function: MSL 5.2.3.6 calls it an alias of
`[[threads_per_simdgroup]]`, but Table 5.5 lists only the latter for fragment functions. Not checked against Apple.

## [[sample_id]] needs the sampleRateShading feature and is not value-checked (#406)

`[[sample_id]]` lowers to `BuiltIn SampleId`, which declares the `SampleRateShading` capability (the
same one `[[sample_perspective]]` varyings already declared; both now share one `OpCapability`). A Vulkan
device must enable the `sampleRateShading` feature when creating the device; a pipeline whose fragment
function has the input then runs it per sample without `sampleShadingEnable`. diffcheck's graphics pairs do not cover
multisampling, so the sample index itself has only been checked by Apple accepting and rejecting the
same sources, not by produced values.

## interpolant<T, P> needs the sampleRateShading feature (#556)

The `interpolate_at_*` methods declare the `InterpolationFunction` capability, so the host must enable the
`sampleRateShading` feature when it creates the Vulkan device. An interpolant is lowered as the number of its
`[[stage_in]]` input: where several inputs share T and P, each method interpolates all of them and selects one.

Refused: a T or P that a template parameter names, a braced offset (`interpolate_at_offset({0.25, 0.75})`), braces
or a constructor call for an interpolant or a struct holding one, any use of a struct that holds one and declares a
constructor, `sizeof` and `alignof` of either, assigning either, an uninitialised one, a const T, an interpolant
that is itself the `[[stage_in]]` parameter, and either in a buffer. Apple (Metal 4.0) compiles all of these that
were tried, which leaves out the first and the buffer; `interpolant<float4, interpolation::perspective>` has size 8
and alignment 8 there. An interpolant returned from a function is accepted, as on Apple.
`interpolate_at_offset` is not clamped to [0, 1). diffcheck's graphics pairs do not
cover multisampling, so `interpolate_at_sample` and `interpolate_at_centroid` are only compared where they give
the pixel centre.

## [[position]] when the fragment function runs per sample (#516)

Apple's `[[position]]` stays at the pixel centre in x, y and z when the function runs per sample (measured on a
Mac, 4 samples). Vulkan's `FragCoord.xy` is then the sample's location. In a function that takes
`[[sample_id]]` or has a `sample_perspective` or `sample_no_perspective` input, mslc replaces x and y with
`floor + 0.5`. What still differs:

- `position.z` and `.w` are what the driver's `FragCoord` holds, which on a per-sample invocation is typically
  the value at the sample, not at the centre (`w` was not measured on Apple). Vulkan has no exact way back:
  derivatives have implementation-defined precision, and the `InterpolateAt*` instructions are specified for
  interpolated inputs, not for `FragCoord`. A depth the function writes from `position.z` differs
  accordingly.
- A pipeline with `sampleShadingEnable` (`minSampleShading`) runs any fragment function per sample, which the
  module cannot see: a function with none of the inputs above then gets the sample's location in x and y.
- A custom sample location (`VK_EXT_sample_locations`) on a pixel's right or bottom edge, coordinate 1.0, would
  give the neighbouring pixel's centre.
- A `[[color(n)]]` function may also run per sample in Metal (MSL 5.5). mslc reads a single-sampled input attachment, which does
  not make Vulkan do so.

## Scoped enums (enum class): enumerators are not constant expressions for the parser (#407)

`enum class E : int { A, B }` lowers with the unscoped-enum machinery: enumerators are folded to
integer literals tagged with the enum, reached only as `E::A` (also through a typedef), and a value
converts to nothing without a cast. The parser's own constant evaluator (array lengths, attribute
indices, another enumerator's initialiser) does not read a scoped enumerator, even under
`static_cast<int>`, which Apple accepts:

- `float a[static_cast<int>(E::B)]` and `[[buffer(static_cast<int>(E::B))]]` are refused with "not an integer constant expression".
- Inside the enum body an enumerator cannot be named bare (`enum class E { A = 1, B = static_cast<int>(A) + 1 }`).
- Only integer underlying types are taken. An anonymous enum and an enum without a body cannot name one.
- A negative enumerator of a scoped enum with an int or long underlying type, named `S::n`, is refused as a unary
  operator on a scoped enum (char and short ones are not).
- An `E*` or an array of `E` passed where overloads take the underlying type's pointer (`uint*`) is not told apart
  from it; Apple rejects the call.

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
using or enum member of a struct is found by its bare name in the struct's fields, member functions and member function templates (their default template arguments too), but `typedef V Self;` naming a class template's own instance is refused. An alias template used as a qualifier (`A<float>::v()`, `X<half>::Inner::v()`)
fails with "not a namespace", and `typename X<..>::Type b = ...;` or `typename X<..>::Type(...)` as a statement in a body
does not parse. An alias template that names itself, or a chain of them, stops at a depth of 64. Non-type
arguments are compared as written, not converted to the parameter's type (`V<float, -1>` is not `V<float, 4294967295u>`), and a specialization whose arguments are or contain `char` or `signed char` at any depth (`S<W<signed char>>`) is refused because mslc has one type for both.

## Class template argument deduction: what is not lowered (#553)

`P p(1u, 2u)`, `P p{...}`, `P p = P(...)` and `P(...)` as an expression deduce from the constructor of the primary
template, or copy an instance. The parser types the arguments itself, and only literals, declared locals, parameters
and file-scope variables, their struct members and array elements, conversions, constructor calls, and an operator
between two operands of one type out of `int`, `uint`, `long`, `ulong`, `float`, `half` and plain vectors of those.
Everything else (a function or method call, an `auto` local, a member of `this`, a swizzle, an enum or enumerator,
`bool`, `char` or `short` arithmetic, mixed types, shifts, packed vectors, matrices) is refused with a request to
write the arguments, as in `P<float>`. A constructor parameter deduces as `T`, `const T` or `thread const T &`;
pointer, array, `vec<T, N>` and nested forms are refused, as are deduction guides, constructor templates, two
constructors that both take the arguments, several declarators, a for-loop initialiser, a file-scope object, and
`P(object)` inside an expression. Refused too is copying from a
conditional with one temporary arm when the class has a copy constructor; the explicit `P<uint> p(b ? q : P<uint>(q))`
is accepted and copies once too often. Empty parentheses after the name declare a function and are refused. An aggregate has no deduction in C++17. A constructor whose parameters all have
defaults is not called with none (as for an explicit instance). `explicit` and the narrowing rule of braces are
not checked.

## Variable templates: what is not lowered (#553)

A program-scope `template <...> constant T name = ...;` of a scalar or vector type, with type, integer and bool
parameters and defaults, is lowered: each use is the initialiser read with the arguments bound and converted to the
declared type, and an integer one folds to a constant. Refused: explicit and partial specializations, arrays,
matrices, structs and enums, a function call in the initialiser (sema would see overloads declared after the
template), and a use in a function template's signature that depends on its parameters. So a template that recurses
on its argument does not end and stops at a depth of 64. The initialiser is checked only where the template is used.
An instance is read once and each use writes its value out: a `float` made of literals by conversions and `+ - * /`
is kept as the number, and any other value that grows past 4096 operations, as a chain of `half` or vector templates
that each use the last twice does, is refused. An instance has no address of its own, and a vector initialiser of another element type is converted where Apple
rejects the implicit conversion. A constant that ends in `>>` as an argument (`Buf<square<3>>`, `v<v<2>>`) is refused
with a request for parentheses, which do not help; write `> >`.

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

## Function constant resource indices and gated vertex attributes: limits (#528)

`[[buffer(c)]]`, `[[texture(c)]]` and `[[sampler(c)]]` are lowered when `c` is a scalar integer
function constant, or an `int` or `uint` constant initialised as one plus or minus an integer literal
(any number of steps). The reflection gives `metal_index_constant` in place of `metal_index`. A gated
`[[attribute(n)]]` field is lowered in a vertex function's `[[stage_in]]` struct. What is not covered:

- mslc refuses, although Apple accepts or may accept them: any other index expression (`a * 2`,
  `a + b`, `[[buffer(a + 1)]]` written in the attribute, an alias `constant int b = a;`), a `long` or
  `ulong` constant, `[[color(c)]]` and `[[raster_order_group(c)]]`, a gated field of a vertex output, a
  fragment input or a struct laid out in a buffer.
- A parameter with no index is refused when another parameter of its kind takes one from a function
  constant. What index Apple gives it has not been measured.
- `is_null_texture` on such a texture, and a write to a float or half colour texture at such an index,
  are refused: the per-draw flag words are found by Metal index. A write through a helper function is
  not sRGB-encoded, whatever the index, as before.
- A clash between indices is refused only when both are the same constant plus the same offset. The
  host has to detect the others, and an index out of range.
- Two `[[stage_in]]` fields with one `[[attribute(n)]]` and exclusive gates are refused as a reused
  attribute. So are gated plain members of a struct passed by value to a user function (MSL 5.8.1.6),
  and gated `[[stage_in]]` fields of a kernel, where `[[stage_in]]` itself is not lowered.
- No host resolves `metal_index_constant` yet, and nothing was run on a GPU. `tools/diffcheck` does not
  read the field.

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
atomic's own type (`uint` for `atomic_uint`, `int` for `atomic_int`, `float` for `atomic_float`, `bool` for
`atomic_bool`) is taken.
Not supported: `&e[1]` (array element), `&e.y` (a struct member; a vector
element is an error in Apple too), a `thread` pointer local passed as the
expected argument, a builtin parameter, `&*&e`, and a `memory_order(0)` style
order (see "Atomic memory orders").

Atomic side: only a device `atomic_uint`/`atomic_int`/`atomic_float` buffer pointer or element
(`&c[i]`, or the pointer itself), `&local` of a scalar threadgroup atomic, or an
atomic member of a struct (`&c->n`, `&r.lanes[i]`, #429; see the entry below), a device atomic pointer
parameter, local, reference or step, or an element of a threadgroup atomic array or pointer into one (#517).
Not supported: `atomic<uint>`, and an alias declared with `using A = atomic_uint` (a `typedef` alias is
supported).

## Atomic members of structs (#429)

An `atomic_uint`, `atomic_int` or `atomic_bool` member (or an array of them) of a struct is a plain 4-byte `uint`
or `int` in the laid-out struct, and `atomic_*_explicit(&s.n, ...)`, `&p->n`, `&p[i].n` and `&s.a[j]` take the access chain to it, in a
device buffer or a threadgroup struct. Compared with Apple by value (diffcheck). Matching Apple, a plain read, write
or compound assignment of the member is refused, and so is a copy of a struct that holds an atomic (a local, a
by-value parameter or a return type): Apple deletes its default and copy constructors. A pointer to a device
struct's atomic member is also kept in a local or passed to a helper (#517). Not lowered: an atomic member of a
`constant` struct (every function on it is refused, a load included) and an `atomic_float` member.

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

A `threadgroup atomic_uint*`, `atomic_int*` or `atomic_float*` argument is lowered: the pointer itself and `&p[i]` name an element.
The argument, `&p[i]` or `p + n` is passed to a `threadgroup T *` helper parameter (#517). Refused, though Apple
accepts it: a reference (`threadgroup T &`) kernel argument, a `void` pointee, and `*(p + n)` written on the
argument itself (a pointer local takes it). Apple itself rejects a duplicate index, an index above 30, `[[buffer]]` together with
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

`enum { TA, TB }; constant Mode km = TB;` (and the same through an argument, a brace leaf or a return)
compiles. Apple rejects it. `requireEnumValue` lets the enumerator of an enum with no name through at every
target. An unnamed enum that a typedef names has that name, and is refused like any other (#560).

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

- An object and a reference operand are found before the arguments run and loaded right before the call
  (`c.get(c.bump(1))`, #550). A reference returned by a call is not a
  place (#551): its value is copied at the call, so code that may then write what it refers to before the copy is
  used is refused (`same(c).get(c.bump(1))`), where Apple reads the new value. The way round is to copy the result
  to a local first, or to name the object itself. A helper's write is read from its body, but what it refers to is
  the whole of any variable the returning function takes by reference or pointer, so these are refused although
  nothing changes: a write of another member (`inner(h).get(h.other.bump(1))`), another element
  (`same(a[0]).get(a[1].bump(1))`, also in a sum of two such calls, and `at(a, 0).get(a[1].bump(1))`), a reference
  argument that is not the one returned (`second(c, d).get(c.bump(1))`), and two reference parameters of a helper,
  which may name one variable (`same(c).get(d.bump(1))` inside `f(thread C &c, thread C &d)`). So is a write in a
  branch that is not taken. A conditional's condition and indices are
  evaluated once and saved, each arm's in its branch. Refused, when an argument does more than read: a conditional
  with an arm that mslc cannot load again, namely a reference returned by a call or by a user `operator[]`, or,
  where the conditional has a side effect, an arm through a pointer or one that is an assignment or a step.
- A `const thread T &` parameter, and the object of a `const` member function, is a copy, except where the function
  has another parameter that can write a `thread T` (a non-const reference or pointer, or the object of a non-const
  member function): then it is a pointer, and a whole variable or a reference parameter is passed itself (#574).
  Anything else is still copied, so it does not see a write made through the other parameter during the call, and
  silently gives the old value: a member or element beside its object (`el(c.n, c)`, `c.go(c.seed)`, `f(a[1], a)`),
  the whole object beside a member of it (`w(c, c.d)` with `uint w(const thread C &a, thread D &d) { d.x += 1u;
  return a.d.x; }`), `*p`, a reference bound to an element, `*this` in an inlined `operator[]` on an element, and a
  conditional or comma expression. Two mutable references are mostly refused there ("passes the same variable
  through two reference parameters"), but are as silent where one place is named through a pointer or a local
  reference to the whole object (`thread C &r = c; w(c.n, r)`, `w(r.n, c)`), or where two reference parameters are
  one object (`uint h(thread C &p, thread C &q) { return w(p.n, q); }` called as `h(c, c)`, `p.w(q.n)`); master too.
- Because such a parameter is a pointer, a write through another parameter of the same type now counts for a
  reference a function returned: with `const thread C &id(const thread C &a)`, `g(id(a), b.n++)`, or `r += id(a)`
  for a struct with `operator+=`, where `r` or `b` is a `thread C &` beside `a`, is refused. Copy the result to a
  local first (`C t = a; r += t;`).
- A receiver that is a call returning a struct by value (`make().add(1.0f)`) works on a temporary copy (#471). One that
  is a call returning a reference (`(a += b) += c`) is refused, because a reference-returning call returns a copy.
  A member or element of a returned value (`make().inner.add(1.0f)`) is refused too; Apple accepts both.
- A receiver whose expression has a side effect is evaluated once when it is an element of a thread array
  (`a[j++].add(1.0f)`); otherwise it is refused, where Apple accepts it.
- A `this`-returning member (`Acc &add(...) { return *this; }`) is refused earlier: a reference return is not lowered.
- The same copy-in and copy-out limits as any reference argument apply (an argument that reads the receiver's root
  through a pointer, or writes it, is refused).

## A const member function's receiver aliases a member reference argument (found 2026-11-15, pre-existing)

`struct S { float a; float b; float m(thread float &x) const { x = 7.0f; return a; } };` and `s.m(s.a)` return 7
in Apple and 1 in mslc: the receiver is passed by value, so it is not the object the reference names.

## Member arrays as pointers

A one-dimensional C array member in device or constant memory (`s.v`, `p->v`) is a pointer to its first element
where a pointer is taken: a helper argument, a pointer local, `s.v + n`
(`tests/diffcheck/kernel/member_array_decay.metal`). Not lowered, each a loud error: a `thread` or `threadgroup`
member array, a member array of packed vectors or `bool`, a two-dimensional one, and `*s.v`.

## The address of a member or element

`&s.m`, `&s.a[i]`, `&p->m` and `&r` of a device or constant reference are pointer values when the place is in
device or constant memory, packed vector members included (`tests/diffcheck/kernel/packed_member_address.metal`).
Apple accepts, and mslc refuses (each a loud error): the address of a `bool`,
atomic or array place outside an atomic function's argument, and of a place in `thread` or `threadgroup` memory
(`&s.b` of a local struct).

## Device reference parameters of helpers: what is not lowered

A `device T &` or `const device T &` helper parameter is passed as the address of the argument, which has to be a
variable, element or member in device memory of exactly T. Apple accepts, and mslc refuses (each a loud error):
a reference to an array (`device float (&a)[4]`) or to an `atomic_float` member of a struct, `threadgroup T &`, a
conditional of two device lvalues as the argument, and a function template deducing a `const` T from a `const`
device argument of a `device T &` parameter, or deducing T from a device argument of a `T &` parameter.

`bool` and packed vector references are lowered (`tests/diffcheck/kernel/device_reference_bool_and_packed.metal`,
`device_reference_bool_vector.metal`): a `bool` is read and written as its byte, a packed vector with its own
alignment, and a packed place does not bind a reference to the unpacked vector, or the other way round.

## Member functions in an address space

`device`, `constant` and `thread` member functions and references returned in any of these spaces are lowered,
and so is a `threadgroup` `operator[]` that returns a reference. Apple accepts, and mslc refuses (each a loud
error): a `threadgroup` member function that returns early or takes a reference, pointer or resource (one of
statements and a final return, with value parameters, is inlined at the call:
`tests/diffcheck/kernel/threadgroup_member_calls.metal`), one that returns a reference other than `operator[]`. A store through the reference a named member function or a
helper returns (`s.at(1) = 2`, `pick(out, i) += 1`, `inc(pick(out, i))` for a `device T &` parameter) inlines the
callee (`tests/diffcheck/kernel/reference_return_writes.metal`). It is lowered when the callee is the only function of
its name, not a template, is statements then one final `return <place>;`, takes values, device or constant pointers
and device or thread references, and the call gives every argument. Refused otherwise; so is binding a reference local
to the result of a `const` `operator[]` of a device object. `->` on a device or constant pointer calls a member
(`tests/diffcheck/kernel/device_pointer_member_calls.metal`); `(*(c + 1)).f()` on a `constant` pointer is still
refused as not in the constant space.

## Helper parameters in the constant address space: what is taken, what is not (#232 f)

A `constant T &c` or `const constant T &c` helper parameter is read-only memory, so it is passed as the
value. Its argument has to be a place in constant memory (a constant buffer parameter or an element or member
of one, a file-scope constant, a constant reference parameter of the caller) of exactly T, with no
conversion; anything else is a diagnostic (Apple refuses a thread or device argument, a literal and a
converted value too). Not lowered, each a loud refusal: a conditional of two constant lvalues as the argument
(`c ? a : b`; Apple takes it as an lvalue), `constant T *` or `constant T *&` parameters, a `constant T &&`, and taking `&c` of the parameter. Overload ranking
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
  a comma or a conditional whose arms agree (#306), and for a class template instance those of its type arguments
  too (#561; an assignment or a cast to a struct is not lowered as an argument at all, and `enumOf` has no case for an assignment). Not followed: the namespace of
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
measured with `xcrun -sdk macosx metal`. mslc rejects all of them, deliberately. The decision is a
rejection with a clear diagnostic ("a string literal is not lowered; mslc has no string type,
so char pointers, char arrays and bool-from-pointer are not lowered"; "a prefixed string
literal ..."), not an accident.

Why: no corpus shader uses a string literal, and a char pointer to one has no SPIR-V
representation without a constant char array plus a pointer into it.

What accepting them would need: a constant char array lowering (a Private or UniformConstant
variable with an initializer), a pointer type for `const constant char *` as a value, array
decay and indexing of a literal, adjacent literal concatenation and `sizeof` folding in the
parser, and prefix and raw-string lexing.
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
  accepts: a function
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
- A function template's prototype and definition are one template when they differ only in names, `class` or
  `typename`, a top-level `const`, `inline` and the order of the qualifiers before a `*` or `&`. A default argument
  that only a declaration gives is used by the definition. A template parameter default is read where it was written,
  with the names it had there. A function parameter default is carried over when every identifier in it is a template
  parameter of its own declaration (renamed), a keyword, or a built-in MSL scalar, vector or matrix type name that
  nothing declared so far is also called (`T(1)`, `0u`, `float3(0.0f)`, `sizeof(T)`); any other is refused only where
  a call has to use it ("... that is given on another declaration and names "h" is not lowered; write it on the
  definition instead"). An unnamed parameter may have a default in any function but an entry point. Accepted where C++ rejects (no wrong
  value): a function default first given by the definition, and a call above a later declaration that relies on the
  default it adds. Refused as a redefinition where C++ has two templates: `namespace N { template <typename T> uint
  f(T, S) {...} struct S; template <typename T> uint f(T, S) {...} }` with a `struct S` outside `N` too. Still taken
  for two templates, so a call is ambiguous: another spelling of one type (`unsigned int` and `uint`, `metal::float4`
  and `float4`, a typedef name), `T a[4]` and `T *a` or `T a[2 * 2]`, `static` or an attribute written on only one of
  them, a name after `__restrict`, an integer parameter named like a builtin type (`int uint2`), and `const` in
  another place in the return type.
- Not diagnosed (mslc is more lenient than Apple, no wrong value): a default repeated on a redeclaration
  (Apple: "template parameter redefines default argument"); an `enable_if<false>` or an undeclared trait in a template that is never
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
- Partial ordering covers values, pointers, vectors, class template instances and the `const` of a reference.
  Reported ambiguous even where C++ prefers one: a value beside a reference (`B<T>` or `vec<T, 3>` by value beside
  `const thread T &`, `T` beside `const thread B<T> &`, `vec<T, 3>` beside `const thread vec<T, N> &`), arrays. If either
  of two templates cannot be read without the call's explicit arguments (for example when a parameter uses a
  computed non-type expression like `C<T, N + 1>`), both are compared with them put in, which can leave a call
  ambiguous that C++ resolves, accept one that C++ calls ambiguous, or silently pick another template than C++.
  A bare unbound non-type parameter in a class template instance (`f(C<T, N>, R)` beside `f(C<T, 3>, U)`) is
  ordered as written (#583). Some calls with an
  explicit const argument are ambiguous too: `f(const thread T &, thread T &)` beside
  `f(thread T &, const thread U &)` called `f<const uint>(c, c)` (clang++ picks the first; the preference for
  `const` is applied per parameter).
- The result type of `f(x)` is known only once T is deduced, so `f(s).field` on a struct result is refused
  (it reads as a swizzle), and an unqualified call whose argument is such a call and whose name a function in
  a namespace shares is refused (argument-dependent lookup would need the struct). Assign the result to a
  variable first.
- Approximated: a value whose type is not read from the declarations deduces the unpacked vector, so `sizeof(T)`
  there can be 16 where Apple's is 12 and a pointer overload of the unpacked vector wins: a shift (`<<`, `>>`, `<<=`),
  a braced sum (`p + packed_uint3{1, 2, 3}`), and standard library math built-ins (`normalize`, `max`, `min`,
  `clamp`, `abs`, `select`) on packed vectors. A helper call, once lowered, has its callee's return type, also
  inside operators, swizzles and conditionals (and built-ins no longer reject packed call results, though they
  deduce unpacked).
- A trait of a type parameter inside `conditional_t` inside `enable_if_t` in a return type
  (`enable_if_t<true, conditional_t<!is_enum_v<T>, T, int>>`) is refused for every `T`.
- Deduction from an anonymous enum, from a pointer that is not a local array, and from a texture is refused.
- A call used where its type is needed before its arguments are evaluated (an argument of another overloaded
  call) is refused when the functions of that name write different return types, a template's `T` beside a
  concrete type included.
- Overload resolution refuses an unscoped enum whose underlying type is not int (a value past INT_MAX) when a
  parameter is arithmetic.
- Not lowered: `vec<T, N>` and other template-id types in a signature, `typename T::type`,
  default function arguments, enum-typed non-type parameters.
- A constant used in a function body above its declaration (`float g() { return K; } constant float K = 5.0f;`)
  is accepted for a plain helper and for an instance, where Apple reports an undeclared identifier. This is
  older than templates (the file-scope constants a function sees are not limited to the ones above it).
- Inside an instance, a call whose arguments name a parameter of the instance's template type is looked up
  through its struct arguments' namespaces at the end of the file (clang's point of instantiation). A call
  whose arguments do not (a local, a literal) is bound where the template is declared in Apple; when a
  function it could take is declared below the template, mslc refuses it. A local that has a dependent type
  (`T y = x; g(y)`) is treated as not dependent, so that case is refused too when such a function exists.
- A struct declared below a function template cannot be named in it. Accepted anyway: a lower-case name that the
  library's headers use too, also as an identifier only (`struct x`, `struct size`, `struct max`), once an instance is
  given that struct. It then reads that struct.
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
  `class` and `union` templates, a base list, a forward declaration (also refused in a
  plain struct),
  instantiation deeper than 64 (Apple: 1024), and any error inside the instance.
- `sizeof`, `alignof` and an array length in a function template see an instance that only the call names (#548).
  One of a class template with a constructor does not ("not a struct this source has declared"); Apple takes it.
- An instance first named inside a function template or a member function template (`Box<T> b;` with T the
  template's parameter, `Box<float>`, `Box<Box<T>>`, `Vn<float, N>`) works (slice 5d). The throwaway parser that
  reads a function template's instance cannot declare a struct, so it asks for the instance and the file is
  parsed again with it made where its class template and argument types are first declared (one more parse per
  distinct instance, at most 64: more is refused). Refused: an argument type declared after the function template;
  a file-scope name the class template spells that is declared
  anywhere after it (a loud false refusal when it is unrelated); and a using declaration or directive after the
  class template in a scope it reads from, checked at the end of the file. Explicit instantiation of an entry point
  (`template [[host_name("kf")]] kernel void k<float>(...)`, vertex and fragment included) is lowered (#341);
  without `[[host_name("...")]]` mslc gives the specialization the template's qualified name. MSL 5.1.11 says only
  that specializations share a name; Apple's spelling for a template in a namespace is not measured.
  `[[host_name("...")]]` on a helper, conflicting parameter attributes on the instantiation, and an instantiation
  named like a helper function (with or without `host_name`) remain refused (Apple accepts a `host_name` shared with
  a helper, and ignores conflicting attributes on named instantiation parameters).
- A deduced instance in a function template's signature (`T unbox(Box<T>)`, `Box<Box<T>>`, `Pair<A, int>`, `Box<T>
  make(T)`) works (slice 5e): the instance is a marker type while T is being deduced, and an argument that is an
  instance of the same class template gives T its argument (one T named twice must agree, also with a plain `T x`).
  Refused: `Box<T>*` or an array of instances as a parameter; a computed non-type expression in an instance
  (`Vn<T, N + 1>`, whereas a bare non-type parameter `Vn<T, N>` is deduced, #583); an instance that leaves an argument to its default while a parameter is still
  to be deduced (`D<T>` for `D<T, U = int>`); an instance over a deduced parameter in a return type used as
  `make(x).field` (`f(x).field` is refused for every template). `f(Box<T>)` beside `f(T)` takes the first, as in
  C++.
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
  refused ("is declared after the class template that uses it"), as is a static member function of a struct declared
  after it: clang
  reads it from the definition, so using the later one would change the value (a shadowing `N::K`) and Apple rejects
  the plain case.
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

- One that is not `const` takes the object by reference, as a member function does (#548), with the same limits
  (above). It may return `thread C &`; the result is a copy, so a second call on it (`c.add(1).add(2)`) is refused.
- A member function and a member template of one name are one overload set (#548). Refused: the two returning
  different structs or enums, `auto` on either, a template-parameter return type (`T get(T)`) beside a plain
  function returning anything, and a static function beside a template. The return types are compared for every
  pair of the name, also where the number of arguments already decides, which C++ takes.
- Refused, loudly: a static member template called through an object (`s.f(x)`; Apple takes it, call it as
  `S::f(x)`), a static and a non-static member template of one name, `explicit`, `virtual` and `friend`, an explicit
  specialisation or instantiation, an out-of-line definition (refused where it is written), a
  template parameter named like one of the class template's, a member template of an unnamed struct, and a call on
  an object in device, constant or threadgroup memory (Apple rejects that too).
- The static and non-static member template check depends on declaration order (#341): a non-static member
  function declared after a static template of its name is accepted, and the reverse order is refused. Apple
  accepts both orders.
- `template <typename U> U static f(U x)` (`static` after the return type) is refused
  because only a leading `static` is read; Apple accepts it (#341).
- The result type of `v.f(x)` is known only once the arguments are deduced, so `v.f(x).field` is refused when the
  template returns its own parameter (it reads as a swizzle), as for a function template. A result that does not
  name a template parameter (`P f(U) const`) is a struct value as usual.
- An instance of another class template that names the member template's parameter (`Box<U>` inside it) works (slice 5d, see above).
- Overload resolution among member templates is the function templates', partial ordering included.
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
constant 1 by default. This diverges from Apple, which answers the full level count of the bound texture; a
shader that loops over it on a mipped storage texture sees one level. With `--storage-mip-counts`
(`MslcOptions::storageMipCounts`) it reads the count the host pushes (#520). Refused then, though Apple
accepts them: the call on a helper function's texture parameter (which does not know its Metal index) or on
an argument buffer member (which has none) or on an element of a texture array picked by a run-time index, and
more textures than the push constants hold (8 in a vertex or
fragment function, 16 in a kernel). A 1D texture or 1D texture array takes no count: the spec (6.13.1,
6.13.2) says it always answers 0, which mslc gives for a storage one only with the option; without it a
storage one gives 1, and a sampled or access::read one gives the image view's count, at least 1, either way.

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
parameters to another function; assigning a whole struct (`a = b;`); and a constant reference parameter of such a
struct. A struct that mixes these pointers with other members, or holds a texture or sampler by value, is taken
apart (next section).

## Structs that hold textures, samplers or pointers in thread memory

A local, a by-value parameter or a `thread S&` parameter whose struct holds a texture or sampler by value, or a
thread or threadgroup pointer beside other members, is taken apart before lowering: each such member (also in a
nested struct or a fixed array of them) is a variable of its own, and the other members stay a struct. In a struct
of resources only (textures, samplers, device and constant pointers) the pointers are variables too, as they are
separate parameters when such a struct is passed. A struct of device and constant pointers and data is an ordinary
value. Helpers may copy, pass, assign member by member and return these structs; `tests/probes/opaque_members/`.

Which texture, sampler or pointer a member names is settled while compiling, so Apple accepts, and mslc refuses
(each a loud error): assigning such a member under a condition or in a loop, or through a reference parameter;
indexing an array of them by anything but a constant; choosing one with `?:`; returning, in such a member, anything
but a parameter (or part of one), or different ones from different return statements; a helper used before its
definition; a braced list as an argument of a call (`look({t, s})`; write `look(Pair{t, s})`); a member function,
a constructor or a union in such a struct; and such a struct in a function template.

## Structs of resources passed by value (MSL 2.12.2, #510)

A by-value parameter of an entry point or helper that is a struct, or nested struct, of device and constant
pointers, textures and samplers is one parameter per member, in declaration order; at an entry point each has the
member's `[[buffer]]`, `[[texture]]` or `[[sampler]]`. A call passing such a struct, or a struct in it, to a helper
passes the members. Numbering, reflection and SPIR-V are those of the separate parameters; a member's reflected
name is its own (`a`, not `s.a`), as in Apple's reflection (measured for buffers,
textures and samplers), so two may share a name and `metal_index` tells them apart. Error messages use the dotted
path. Tests: `tests/probes/struct_params/`, `tests/equivalence/struct_of_resources_*`.

A helper is expanded only when it has one definition and can be rewritten. It is left as written, and passing it
such a struct is an error, when: it is an operator; another function or template has its unqualified name; its body
uses the struct as below; or any call in the unit, in a function nothing calls too, passes it something other than
a by-value struct-of-resources parameter or a struct in one.

Apple accepts, and mslc refuses (each a loud error): such a struct copied into a local, assigned, or bound to a
reference; passed to a function template, a member function or a helper that takes a reference; declared as a local
whose members are assigned; built by an expression that is passed on; a local that shadows the parameter's name; an
attribute on the struct parameter itself; and, as a member, an array (of textures, samplers or pointers), a
reference, a `threadgroup` pointer, `[[function_constant]]` or `[[id]]`. `[[buffer]]`, `[[texture]]` or
`[[sampler]]` is refused in a struct that is laid out in memory or flattened as an argument buffer, also when the
same struct is passed by value elsewhere. A struct with a direct `[[id]]` member is not expanded.

## Argument buffers (#450)

A `constant S&`, `device S&`, `constant S*` or `device S*` entry point parameter whose struct has a texture or
sampler member, or a member with `[[id(n)]]`, is an argument buffer: each texture and sampler is a binding of its
own, a pointer or data member is read from the buffer's memory (and written where it is `device`), and the reflection's `ArgumentBuffer` entry says which
`[[id]]` each member is (design: `docs/argument-buffers.md`). Tests: `tests/probes/argument_buffers/`.

No host reads this entry today: a host has to provide the buffer and an encoder with this layout. Values are
checked by disassembly only, since diffcheck's hosts do not encode argument buffers. The layout (the C layout with
8-byte handles) is a choice, since the specification defines none, and has been compared with Apple's for handles,
pointers and the data members of a few structs only.

A struct of pointers only, with no `[[id]]`, is a plain buffer with no `ArgumentBuffer` entry, though the
specification calls it an argument buffer. So is a struct whose only `[[id]]`s are in nested structs and which
holds no texture or sampler. As a plain struct it is refused a pointer two structs deep
(`struct P { device float* p; }; struct T { P a; P b; };`).

A member's `alignas` raises the reported alignment and rounds the reported length up to it, also for a struct of
textures and samplers only, which used to report 8 and the unrounded end. An `alignas` on the struct itself is not
reported.

A struct member of plain data is one `Data` entry at its first id: the ids 2.13 gives its own members are counted
and not reflected. Other nested structs are one entry per member, named by path, up to 4096 entries (#571).

Apple accepts, and mslc refuses (each a loud error): whatever a member of an ordinary buffer struct is refused for,
an empty struct member, a union of textures or samplers, a texture or sampler in an array of structs indexed by
anything but an integer literal, binding a reference or pointer local to an element chosen by such a value, such a local
declared in a `for` initialiser, an `auto &` or `const auto &` local for a part of a `device` argument buffer (write
the type), copying a nested struct that holds textures, samplers, pointers or `[[id]]` members,
an argument buffer behind a pointer member (of the argument buffer or of a plain
buffer struct, so also a texture in a struct reached through a pointer), indexing a pointer to an argument buffer
past element 0 (Tier 2), taking it by value, copying it as a whole, passing it to anything but a `constant S&`
parameter of a helper that is neither overloaded, a template nor a member (#571), storing into a texture or sampler
member, a cast, pointer local or helper pointer parameter that points at a struct with textures or samplers other
than a local bound to a place in an argument buffer, shadowing its name
with a local, a member in a union or with `[[function_constant]]`, a C array of textures
or samplers (write `array<T, N>`), an array of pointers, and a constant index outside the
array, even in a branch that never runs (`constant int SLOT = 7; if (SLOT < 4) x = a.t[SLOT].read(...)`), which
Metal accepts.

`array<texture2d<float>, N>` and `array<sampler, N>` members are descriptor arrays with a descriptor count of N
(#451). An index that is not a constant is a non-uniform descriptor index: the module declares `ShaderNonUniform` and the
`...ArrayDynamicIndexing` and `...ArrayNonUniformIndexing` capabilities of the resource kind, and the index, the
access chain, the loads and the sampled image carry `NonUniform`. A constant index declares none. In a module with a descriptor array (a helper is emitted once, whichever entry point reaches it first), a helper's texture and sampler parameters
load non-uniform too, since one emitted function cannot tell a uniform argument from a varying one. The host
features and limits are listed in `docs/argument-buffers.md`. mslc does not decide uniformity: it treats every
non-constant index as non-uniform, so a `uniform<T>` index costs nothing extra but gains nothing either. Value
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

## Arrays of textures and samplers (#512)

`array<texture2d<float>, N>` and `array<sampler, N>` are parameters of entry points and of helpers (by value or
thread reference). An entry point's is one descriptor array with its own reflection kind
(`docs/argument-buffers.md`). indium and darling-metal do not read those kinds yet, so such a function does not
compile into a library until they do: darling-metal rejects a reflection with a kind it does not know, and with it
every function of the library. Values are not compared with Apple's GPU: the diffcheck hosts bind no resource arrays.

Apple accepts, and mslc refuses (each a loud error): an atomic on an element of a texture array, a function
template deducing an array of them, `array_ref<T>` and `make_array_ref`, a local
array of textures or samplers, and a program scope array of samplers.

An array without an attribute takes the first run of N free indices. That is our reading of MSL 5.2.1; it has not
been checked against Apple's compiler.

A helper that writes a colour texture it was passed, or tests it with `is_null_texture`, takes the texture's Metal
index as a further parameter and is emitted once per entry point, to read that entry point's flags. The index
is missing in these cases (cristim/mslc#514):

- an argument buffer member has no Metal index: a write to it is not sRGB encoded, in the entry point or in a
  helper, and handing it to a helper that calls `is_null_texture` on it is refused;
- an exported helper of a linkage object (`--compile-library`) keeps the signature its
  importers declare, so it does not encode its writes, even when an entry point of the same file calls it, and
  `is_null_texture` on its parameter keeps it from being exported.

No sRGB write is compared with Apple's GPU by value: the diffcheck hosts make no sRGB texture and push no flags.

A host also has to set the texture flag bits (null, sRGB write) of every element of an array, at
`metal_index + j`; `is_null_texture(t[i])` reads the bit of the element picked.

## Static data members (#532)

A `static constant` or `static constexpr constant` member with an initialiser in the class is the file-scope
constant `S::k`, for class templates one per instance. `static constexpr T k` without `constant` is refused, as
`constexpr T k` is at file scope. Valid source that is refused:

- An initialiser that names a field of the struct where it is not evaluated, as in `sizeof(v)`.
- A member that is not a constant, one without an initialiser, an out-of-class definition, and a member whose type
  is the struct it is in.
- `s.k` where the parser does not know the type of `s`: a call's result, an `auto` local, a conditional, a cast,
  pointer arithmetic (`(s+1)->k`). Write `S::k`.
- Every static member of a class template instance is evaluated when the instance is made, used or not, so one that
  is ill-formed for those arguments (`10 / N` with `N` = 0, `T::nothing`) is refused; C++ takes it.
- Through a template parameter `T` bound to a struct (#555), or a typedef or using of it, `T::k`, `typename
  T::type`, a static `T::f()`, an enumerator `T::e` or `T::E::v`, and `T::I::f` through a member alias are found.
  Refused though C++ takes it: overloaded static member functions (as `S::f`), a name that is both static and not,
  `sizeof(T::field)` of a non-static field, a member enum used as a type (`T::Mode`), any `T::` name in the signature
  of a template while `T` is deduced, an unused default argument that names a member `T` lacks, and a signature that
  names through `T` a member it declares but mslc cannot use there (C++ keeps or drops the candidate; mslc stops).
  Accepted though clang refuses it: `T::template f(a)` without an argument list, `T::h<3>(a)` without `template`,
  and a member type named without `typename` (`T::b`, `S<T>::b`) in a body, in a parameter's type or as a template
  argument (`is_same_v<S<T>::b, uint>`). In a signature, `sizeof`, `alignof` and a functional cast take that
  spelling as C++ does: the candidate drops out (#565). So it does in an alias template's target and a class
  template's default argument that the signature reads; an alias first used outside a signature, which clang
  rejects, is accepted there. The braced `S<T>::b{x}` and the cast `(S<T>::b)x` stop with an error. An explicit
  instantiation of a template whose signature should fail is accepted.
  `S<T>::template I<U>` as a type is refused.
  Where `S<T>` has no member `b` at all, mslc stops instead of dropping the candidate.

`s.k` is a constant expression only when `s` is a name, a member or an element; otherwise the object is evaluated and
the value is no longer constant. `__attribute__((aligned))` and `alignas` on a static member are refused.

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
  `array<T,N>` entry point parameter of values: a buffer holds the array in a struct (which works). Arrays of
  textures and samplers are parameters (next section).
- `thread array<T,N>*` helper parameters, `array<T,N> a[2]` (an array of them), and a member of that kind.
- `auto b = a;`, `a.data()`, `a.fill()` (Apple has none), `a == b` (Apple rejects it too), `array<T,0>` (Apple
  gives it the size of one element), a constant index past the end (Apple takes it, as undefined behaviour).
- `array<T,N>` in a function template signature (class template argument deduction is #341), a `using` alias,
  class template argument deduction (`array a = {1.0f}`: Apple rejects it too).
- A class template takes `array<T,N>` as a type argument, and a function template deduces T as that array from a
  `B<T>` parameter (#548). Refused: `B<array<T,2>>` or `B<array<vec<float,N>,2>>` in a function template signature
  with T or N to deduce, an array of
  textures or samplers, and an explicit specialization or a default argument naming an array.
- An array
  of structs as a member of a struct, brace elision into the array member of a struct (`W w = {1,2}`), and a
  member of a temporary indexed (`mk().a[i]`).
- A reference to an `array<T, N>` in device or constant memory is lowered as a local and as a helper parameter,
  and `threadgroup` as a helper parameter (#576). A `constant` parameter takes a copy, which only its address could
  tell. Refused: an entry point parameter, an array of matrices in a buffer bound by reference and of bool in a
  `device` parameter, a range-based `for` over one (as over any `array<T, N>`), and a threadgroup reference to
  anything but a whole threadgroup local as the argument.
- A matrix element of an array of matrices written through (`c[1][0][0] = x`, as for a C array).
- A reference to a matrix column (`device float4 &c = o[i][1];`) is not lowered; a pointer to one
  (`&o[i][1]` in device memory) is. Stores to an element or a column
  of a buffer, struct-member or threadgroup matrix (`o[i][1][2] = x`, `o[i][3] = v`, `.xy`, compound, `++`) are lowered.
- `alignof(array<...>)`; `f().size()`, `f().back()` and the other member calls on anything but a declared
  object (the parser folds only a declared name, element or member); `array<A,2> n = {a, b}` (arrays as
  elements of a braced list); `typedef array<float,3> v3; v3 m[2];`; `array<float,3> a{...}` and `b(a)`
  (brace and paren initialisation of a declaration); the chained assignment `b = a = c`.

Also refused: as an argument of an overloaded function, an `array<T, N>` that is a struct member, an element of an array
of arrays, a function result, a braced temporary or a file-scope constant ("no matching function"), and one beside an
overload taking `bool`. A local or a parameter of the calling function works; copy the others to a local first.

`array<T, N>` is a class, so no pointer parameter takes it, as in C++ (`T[N]` converts to `T *`, `array<T, N>` does
not): take it as `thread array<T, N> &`, or pass a built-in array. `&a[0]` of an `array<T, N>` as a pointer argument is
not lowered. An array of a packed vector and a pointer to the unpacked one, and the reverse, are refused too (#578).
Still accepted where C++ converts nothing: an array of an enum reaches a `thread int *`, a `threadgroup atomic_uint`
array reaches a `threadgroup uint *`, and a `thread uint3 &` binds a `packed_uint3` variable or element.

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

- `auto&`, `const auto&`, `auto*` and `decltype(auto)`.
- A member function declared `auto` with no trailing return type.
- A trailing return type that is a reference, `decltype((x))` included. `-> decltype(e)` takes the type of the
  value `e` gives, so `e` is refused where a deduced return would be (an enum, an array, a pointer, a resource).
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

## Lambdas

A lambda is a struct of its own with an `operator()`; one in a function template has a type and a body per
instance. A generic lambda's `operator()` is a member template, read once per set of argument types; its capture
default takes every enclosing local its body names, also one the body shadows with its own declaration. A capture by
copy is a field. A capture by reference, and a captured buffer pointer, texture or sampler, is a parameter of
`operator()` that each call passes. Tests: `tests/probes/lambdas/`, `tests/diffcheck/kernel/lambdas.metal` and
`lambdas_templates.metal`.

Apple accepts, and mslc refuses (each a loud error):

- A lambda with such a parameter called anywhere but in the function that created it: passed to a function
  template, called from another lambda, or returned. Passing one to a template needs the template's instance and
  every call of it to take the same parameters.
- Such a lambda called where a captured name is another variable.
- A pointer that is not const captured by copy, an init-capture of a pointer, texture or sampler, and a captured
  thread or threadgroup pointer, array, atomic or threadgroup variable.
- A constant that is not an integer, such as a `const` enum, used without capturing it.
- A reference into device memory captured by reference, `this`, an init-capture by reference.
- `constexpr` or `noexcept`, a lambda at program scope (Apple declares one there and cannot
  call it) or in a template's default argument, and conversion to a function pointer.
- A lambda in a function template's parameter default or a constructor template's initialiser list.
- A file-scope sampler named in a generic lambda, or in a lambda in a function template: pass it as an argument
  or capture a local one.
- Apple accepts, and gives the value shown: a `device auto &` parameter given `o[1]` (5 after `x += 1`), an
  `auto... xs` pack with a fold (6 for `1u, 2u, 3u`) and a lambda in a default argument (8 for `h(4u)`).
- `decltype(x) y` for anything but a local or parameter declared with a value type, and `sizeof` of a lambda's
  call that gives a 3-component vector.
- Two captured members of one mutable lambda passed by reference to a lambda inside it ("may overlap").

The body of a generic lambda that is never called is not checked, as for an unused template: mslc accepts an
undeclared name there that Apple rejects.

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

## `[[render_target_array_index]]` and `[[viewport_array_index]]` values are not compared against Apple

Both lower on a vertex output field, a fragment `[[stage_in]]` field and a fragment parameter (#453, #513). The
diffcheck probe draws to a single-layer target, so the layer and viewport it reads back are 0.

## `[[point_coord]]` and `[[sample_mask]]` values

diffcheck draws triangle lists only, so `[[point_coord]]` has no value comparison (#513), and its draws are
single-sample, so the `[[sample_mask]]` it compares is 1.

## `[[position]]` is the sample's location when the shader runs per sample

`[[position]]` lowers to a plain `FragCoord` load. A fragment function that runs per sample, through `[[sample_id]]`
or an input with a `sample_*` attribute, gets the sample's location from Vulkan, while MSL 5.5 keeps `[[position]]`
at the pixel centre, `center_no_perspective` included.

## An unused built-in `[[stage_in]]` field still demands its device feature

Every built-in field of a fragment `[[stage_in]]` struct gets an Input variable, read or not, so a
`[[primitive_id]]`, `[[sample_id]]`, `[[render_target_array_index]]` or `[[viewport_array_index]]` field declares
`Geometry`, `SampleRateShading`, `ShaderLayer` or `ShaderViewportIndex`, and the device must enable the feature.

## A fragment-only built-in in a vertex function's returned struct is refused

`[[front_facing]]`, `[[point_coord]]`, `[[primitive_id]]`, `[[sample_id]]` and `[[sample_mask]]` are absent from the
vertex outputs of MSL Table 5.4, so a struct carrying one cannot also be the vertex return type. Apple's compiler
has not been asked about this case.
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
  - a named member function returning a reference (`thread float& at(int) thread`, "expected a field name"), and a
    reference-returning `operator[]` defined outside its struct;
  - an `operator[]` member template, and the call spelled `a.operator[](i)`;
  - an overloaded or template function returning a reference as a write target, and `(a += b) += c`;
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

## Atomic memory orders (#524)

The atomic functions take `relaxed`; a load also `acquire`, a store `release`, an exchange `acquire`, `release` or
`acq_rel`, and compare_exchange_weak those three as its success order and `acquire` as its failure order (MSL
6.16.1). An `acquire` failure order strengthens a weaker success order, which SPIR-V requires. The optional
`mem_flags` argument (6.16.4) selects the memory the order covers; without it the order covers buffers,
threadgroup memory and textures, and `mem_none` orders nothing. The specification states no default, so a Mac
comparison of the emitted AIR's behaviour has nothing to check this against but 6.16.1.2. A Mac probe of what an
omitted `mem_flags` orders is open.

Refused: `memory_order_seq_cst` on every atomic function (Vulkan disallows SequentiallyConsistent); any order but
`relaxed` on the fetch functions, as 6.16.4.5 says, although 6.16.4.5 also gives them a `mem_flags` overload and
Metal 4.1 may accept more (a Mac probe is open).

`threadgroup_barrier` and `simdgroup_barrier` take the Metal 4.1 forms of 6.10.1, `(flags, order)` and
`(flags, order, scope)`, at any `-std`. The execution scope is the function's own and the memory scope is the argument;
`memory_order_seq_cst`, the default, is AcquireRelease; `memory_order_relaxed`, `mem_none` and `thread_scope_thread`
leave an execution barrier with no memory semantics. Without a scope argument a `threadgroup_barrier` over device or
texture memory keeps its Device memory scope, wider than the specification's default of `thread_scope_threadgroup`.
An order or scope that is not an enumerator written at the call is refused. The specification names no invalid order
for a barrier, so all five are taken; whether Apple does is not measured.

`simdgroup_barrier` is also lowered in a fragment function (6.10), as a Subgroup `OpControlBarrier` that orders buffers
and textures only: a fragment has no threadgroup memory, and `thread_scope_threadgroup` is refused there. The host
needs subgroup operations in the fragment stage. `threadgroup_barrier` outside a kernel stays refused, and so is
`simdgroup_barrier` in a vertex function.

mslc accepts an order spelled as the enumerator, `metal::`, `memory_order::` or `metal::memory_order::` qualified,
and rejects the rest, including `(memory_order)0`, `memory_order(0)` and a `constexpr memory_order` constant,
which Apple accepts when it evaluates to an order the function takes. A local variable of type `memory_order`
does not parse yet.

A local variable that shadows the enumerator is not noticed: `uint memory_order_relaxed = 3;
atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);` compiles in mslc and Apple rejects it. The order
check compares the spelled name, and looks up only file-scope constants.

The acquire, release, `mem_flags` and `atomic_thread_fence` forms of Metal 4.1 are accepted at any `-std`.

These orders synchronise ordinary buffer data only as far as `threadgroup_barrier` does, since buffer accesses are
not decorated Coherent. Publishing data between threadgroups needs `coherent(device)`.

`using metal::memory_order_acquire;`, `_release` and `_acq_rel` are refused as "no member named", though Apple's
library has them: `src/stdlib_names.inc` is generated from older headers (`scripts/gen_stdlib_names.py`), and the
`stdlib/names` test keeps it equal to the generator's output, so it has to be regenerated from Metal 4.1 headers.

## Standard attributes: where they are read, and what stays refused (#547)

`[[maybe_unused]]` and `[[deprecated]]` (with or without a message) are read and dropped on variables, parameters,
data members, functions, classes, enumerations, enumerators and type aliases; `[[nodiscard]]` on functions, classes and
enumerations. No warning is given for a discarded result or a deprecated name. `[[likely]]`, `[[unlikely]]`,
`[[unroll]]`, `[[unroll(N)]]` and `[[clang::loop_unroll(...)]]` are read and dropped ahead of a statement.

Apple's compiler (Metal 4.0, macOS 26.7.3) compiles an unknown attribute (`[[foo]] uint x = 1;`); mslc refuses it,
so that a misspelled `[[bufer(1)]]` is not dropped silently. The attributes of a function template that nothing
instantiates are not read, so a misspelled one there goes unnoticed.

Valid and refused here:

- On a namespace (`namespace [[deprecated("m")]] n`): "expected a namespace name, found [".
- After the name of a member function (`uint f [[maybe_unused]] () const`): "a member function is not lowered yet".
- After the name of a function template: "an attribute in the declaration of function template ... is not lowered yet".
- A trailing comma ahead of a function (`[[maybe_unused,]] uint h()`): "expected an attribute name in [[...]]".
- A list, also an empty one, between a type and its name (`uint [[]] x`): "expected a variable name, found [" (a
  parameter or a member says the same of its own name).
- A hint ahead of a `case` label (`[[likely]] case 1:`): the label is not read after a list.
- A trailing comma ahead of a constant or a typedef (`[[maybe_unused,]] constant uint c = 1;`): "expected an attribute name in [[...]]".
- An empty list after a function's parameters (`uint h() [[]]`): "attributes on helper function ... are not lowered yet".
- `[[gnu::...]]`, other `[[clang::...]]` and `[[no_unique_address]]`; whether Apple takes the last needs a Mac probe.

A scoped enum in a struct body (`struct A { enum class [[maybe_unused]] E { e0 }; };`) is refused with or without the
attribute. Accepted although C++17 refuses it: two Metal attributes without a comma (`[[buffer(0) function_constant(c)]]`),
and a list between the specifiers of a function (`static [[maybe_unused]] inline`). Also accepted: a standard attribute after a parenthesised local
(`uint (x) [[maybe_unused]] = 1;`), and a hint ahead of `typedef`, `using` or `static_assert`. Where C++17 forbids a standard
attribute in type position (`uint [[maybe_unused]] x;`) mslc refuses without naming it.

## C++-spelled function attributes: what stays refused

`[[kernel]]`, `[[vertex]]`, `[[fragment]]` (alone, in a list, repeated, in a namespace), `[[early_fragment_tests]]`
(EarlyFragmentTests execution mode; with a `[[depth]]` output it is refused, as Apple does),
`[[max_total_threads_per_threadgroup(n)]]` (validated, dropped: it has no SPIR-V effect) and `[[visible]]` /
`[[stitchable]]` on helpers are lowered. `[[host_name("s")]]` on a kernel, vertex or fragment
function names its entry point and reflection entry (MSL 5.1.10). Entry points of one source name are lowered when
their parameter types differ and so do their names (`host_name`, or the source name); two entry points of one name
are refused, also when `--stage` selects only one of them, which refuses a vertex and a fragment function both
called `main0`. That follows MSL 5.1.10, and Apple's compiler does the same. A host name of an explicit instantiation
that equals the name of a helper function is refused too, where Apple accepts it. MSL 1.5.1 says that graphics and kernel functions cannot be overloaded; Apple's compiler (Metal 4.0)
accepts overloads with host names across stages, in a namespace and with one overload that has none, and mslc does
too. `volatile` tells two overloads apart on a pointer or reference, not on a parameter `T v[]`. A call of an entry
point is refused. The name takes only the
escapes `\"` `\'` `\\` `\?` `\n` `\t`. Still refused with a "not lowered" diagnostic: `[[host_name("s")]]` on a
visible function. `[[user_annotation("s")]]` on an entry point, an entry-point template (stage in the list or as a
keyword) or an explicit instantiation is the entry's `user_annotation` in the reflection (MSL 5.1.12). Two different annotations on
one template, are refused.
`[[required_threads_per_threadgroup(x,y,z)]]` on a kernel is a literal `LocalSize`, and the reflection has
`required_threads_per_threadgroup` (MSL 5.1.3; Apple takes it only at `-std=metal4.0`, and mslc has no
language-version switch, so it is always accepted). Metal fails pipeline creation when
`requiredThreadsPerThreadgroup` differs; mslc cannot, so the host has to. It is refused on an entry-point template or instantiation, and the size is not checked against
`[[max_total_threads_per_threadgroup]]`. Still refused: a namespaced spelling such as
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

mslc accepts what Apple rejects around it: an implicit conversion from T, `uniform<int> b = z` with `z` an `int`
that is not a constant (Apple needs `make_uniform(z)`), `y += x` with `x` a `uniform<int>` (ambiguous in Apple), a member
access such as `.y` on a `uniform<ushort2>`, `make_uniform(n, 1)` (the comma expression becomes `(n, 1)`),
and `array<array<uniform<int>, 2>, 2> x = {{1, 2}, {3, 4}}` (Apple needs uniform elements). `is_uniform`
and `is_uniform_v` are not lowered.

`<metal_array>`, `<metal_numeric>`, `<metal_simdgroup_matrix>`, `<metal_config>`, `<metal_compute>`,
`<metal_simdgroup>`, `<metal_uniform>`, `<metal_limits>`, `<metal_type_traits>` and `<metal_interpolate>` read as `<metal_stdlib>`. Apple also accepts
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

## atomic<T> spellings, atomic_bool and 64-bit atomics (#524)

`atomic<int>`, `atomic<uint>`, `atomic<int32_t>`, `atomic<uint32_t>` and `atomic<float>` (with or without `metal::`) are read as
`atomic_int`, `atomic_uint` and `atomic_float`, and `threadgroup atomic_int c[4]` is lowered as a Workgroup array whose
elements `&c[i]` the atomic functions take (`tests/diffcheck/kernel/atomic_threadgroup_array_spellings.metal`). Still
refused, with a diagnostic: `atomic_ulong`, `atomic<ulong>` and `atomic<T>` of any other element type, and a
two-dimensional threadgroup atomic array.

`atomic_bool` and `atomic<bool>` (MSL 2.6) are lowered as threadgroup and device variables, pointers, references,
arrays and struct members (#524, #544): store, load, exchange and compare_exchange_weak (6.16.4.1 to 6.16.4.4), on a
uint holding 0 or 1, since SPIR-V has no atomic on OpTypeBool. It has size and alignment 4, as measured on Apple's
compiler (Metal 4.0). `constant` ones are declared and no atomic function takes them, as for `atomic_uint`.

A word other than 0 or 1 (which only the host or a write through another type can leave there) reads as true, as
on Apple's GPU (Metal 4.0): load and exchange give true, and compare_exchange compares the word itself, so with
`expected == true` it fails, leaves the word and leaves `expected` true. A loop that retries until it succeeds does
not end on such a word.

A kernel's own `device atomic_bool &c [[buffer(n)]]` parameter is declared, but the atomic functions do not take it
(`&c` is refused), as for `atomic_uint`; take a pointer.

Constructing or assigning an `atomic_bool` value, or a value of a struct that holds one, is refused: atomics are not
copyable (MSL 2.6). The same on a struct that holds only other atomics is still accepted (`p[1] = p[0]`,
`p[2] = S{...}` into a buffer element), though a copy into a local is refused.

A device atomic pointer or reference is a helper parameter or a local (#517): it is the buffer address itself. A
threadgroup one names a whole Workgroup variable, which the helper is emitted against, and for an array element an
int offset.
`alignof(T)` is not lowered for any type.

Apple accepts and mslc refuses (each is a diagnostic, not a miscompile): `atomic<long>`, `atomic<ulong>`,
`atomic<half>`, `atomic<uchar>`, `atomic<short>`, `atomic<uint2>`, `atomic<const uint>` and `atomic<enum type>`; `atomic<T>` with
a template parameter as T (and `atomic<T>` inside any template); helper functions that return an atomic pointer; and `foo::atomic<uint>` where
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
- Around such a template, also refused loudly where Apple accepts: `sizeof` or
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
  `array<vec<T, N>, K>` parameters.
- A parameter that is a reference to an array has limits of its own: see "References to arrays as parameters".
- A packed argument deduces a packed `T`, and `vec<T, N>` does not take it, as on Apple. A value does not say whether
  it is packed, so this is read from the expression, in a file that names a packed type. Where it cannot be told (an
  `auto` local of a template's result whose argument is untyped) the call is refused if a template takes a packed type
  or a plain `T`, or a packed function competes with another candidate; Apple accepts these. Against `vec<T, N>` or a
  non-template alone such an argument is taken as a vector, which Apple may reject.
- `array<T, N>` in a template whose `T` is deduced as a packed vector is refused, as `array<packed_float3, N>` can be.

## `matrix<T, C, R>` and `packed_vec<T, n>` (#540)

They are read as the types `floatCxR`, `halfCxR` and `packed_Tn`, and deduced as `vec<T, N>` is, so what the section
above says of `vec<T, N>` holds for them, except:

- A matrix size outside 2..4 is refused also in a signature (`matrix<T, N + 1, N>` of a 4x4), with no placeholder type.
- `packed_vec<bool, n>`, which Apple compiles, is refused: a packed bool vector has no storage layout in mslc.
- A partial specialization over them is refused, as over `vec<T, N>`.
- `matrix<T, C>` is `matrix<T, C, C>`. The specification (2.3) lists three arguments; the source is the declaration
  Apple's compiler prints in a diagnostic (`template <typename T, int Cols, int Rows = Cols, ...>`, metalfe-32023).
- A `packed_vec<T, N + 1>` that comes to 5 in a signature (N = 4) is an error even when another overload is viable.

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
`tests/diffcheck/kernel/alignas_layout.metal`; array typedefs, named unions, block structs and compound literals in
`typedef_array_layout.metal`, `union_named_layout.metal`, `union_field_layout.metal`, `local_struct.metal` and
`compound_literal.metal` there.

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
  keyword of an anonymous union. Apple accepts each. An anonymous struct outside a union and a union with a declarator
  are not lowered at all, with or without it.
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
- A struct defined in the body of a function template (an instance of one declares no struct), a struct defined
  inside a struct body (`struct S { struct I { float a; } in; };`), `const struct L {...} l;`, a variable and a struct
  of one name in one block, a block's struct as an explicit argument of a function template (`sz<L>()`; as a class
  template's argument it works), `alignas` on a block's `struct F;`, a local `enum` and a local
  `typedef struct {...} L;`, and a default member initialiser (`struct L { int a = 1; };`, refused at file scope
  too). A struct or union defined in a block is otherwise lowered (#504), with its alignas,
  member functions, declarators after the brace and the block's scope; a block's `struct F;` is a new incomplete
  type, as in Apple.
- Array typedefs (#504 lowers `typedef float V[2];`, an array of one, a field and a parameter of one): a pointer or a
  reference to one (`device V *p`, `threadgroup V *p`, `constant V &c`, `thread V &r`), one without a length
  (`typedef float V[];`), one of an unnamed struct or enum (`typedef struct {...} B[2];`), a typedef that declares
  several names, a block's typedef that hides a file-scope name (any typedef, as before #504), an array
  typedef as a template argument, a row of a two-dimensional array passed to a `V` parameter (`f(u[1])`), and a
  member of one initialised in a constructor's list (`S() : v{1, 2} {}`).
- Compound literals (#504 lowers `(T){...}` of a struct, scalar, vector, enum and array, also as a sizeof or alignof
  operand): `(float[]){...}` without a length, one of a pointer, one of a struct with constructors, an array one
  passed to a pointer parameter, and brace elision into an array member (`(S){3, 4}` for `struct S { int a[2]; }`).
- A file-scope struct constant with an array member is folded (#504) and read as a whole; an element of that member
  (`g.a[1]`, `g.a[i]`, `g.m[1].y`) is not lowered ("g is not a parameter or local"). Copy the constant to a local
  first. An empty `{}` for a vector or matrix member of a struct constant is refused ("a float4 constant takes 4
  values, found 0"), as before #504; Apple zeroes it.
- An unnamed array parameter (`float f(float[2]);`) is refused with "brackets are not allowed here", though it is
  valid; a helper takes no unnamed array either way.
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
- `sizeof`/`alignof` of an `auto` local or `auto` reference whose initialiser may be a packed vector that is not typed
  without evaluating it: refused, since the value does not say whether it is packed, as is passing such an `auto` where
  the packing chooses the function. That is `iv + (pi << 1)` with `pi` a `packed_int3` (Apple: unpacked), a copy of
  such an auto, the result of one of several templates when one returns `auto`, of a template
  named as a library function, and an operator whose left operand has no known type beside a packed right one
  (`dot(p, q) * p`, `normalize(p) + q`).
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
- A union value: a named union (#504) is lowered where an anonymous one is, through a buffer pointer, member by
  member, also as a field (or an array field) of a struct in a buffer, at any depth. A local `union U u;`, a local of a struct
  that has a union field, a copy of just the union field or of a sub-struct that contains one
  (`out[i].many[0] = in[i].many[1];`; the whole top-level element copies), an argument and a return value are refused. Two things
  stand in the way of a value form. A union is stored as bytes and a member is reached by casting the buffer
  pointer; a `Function` variable has no pointer cast, so every read and write of a member would be bit casts of
  bytes, and the emitter's stores, compound assignments, swizzle writes and reference arguments all work through a
  typed address. And a value struct's SPIR-V member index is the field's index in the declaration, where a union's
  members share one slot, so each place that indexes a value struct by field would need the storage layout's map.
  A union member that is a struct or an array is refused where it is used (`union U { int a[2]; int b; };` alone
  compiles, with Apple's size); a union inside a union and a field declared with a union definition
  (`union U {...} u;`) are refused where they are written.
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

Apple's pipeline compile is interrupted (`XPC_ERROR_CONNECTION_INTERRUPTED` from `newComputePipelineState`) for a
struct that has a `uchar3` member in an anonymous union beside an `alignas` union and an `alignas(32)` union field, so
that layout could not be compared.

Apple's own compiler crashes (exit 139) when a kernel uses a struct whose forward declaration had an ignored
`alignas` (`struct alignas(1 << 30) Fwd; struct alignas(8) Fwd {...};`); the probe for that case has no kernel use.
It also crashes on a class template declared with `alignas(16)` and again with `alignas(0)` or an ignored value, so
those orders have no Apple answer; mslc applies the rules for a struct to them.

A block-scope struct that was forward-declared and used through a pointer before its definition (`struct F; device F *p = (device F *)o; struct F { ... };`) is refused with `undeclared type "F"`, although F is declared. The refusal is loud and the fix is to define F before the pointer is used; the message is misleading, not the lowering.

In a block, a struct named like an earlier typedef of the same block (`typedef float S; struct S { int a; };`) is refused with the file-scope text "redefinition of S: declared as typedef and again as struct".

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
- `packed` on a named union (`union __attribute__((packed)) U {...};`, or after its closing brace).
- A `bfloat` or `bfloatN` member that packed leaves unaligned (also any `bfloat` in a packed struct with no alignment of
  its own, since that struct may start at any byte).
- `typedef P __attribute__((packed)) PT;` (Apple ignores the attribute with a warning).
- `#pragma pack(N)`, `#pragma pack(push, N)` and `_Pragma("pack(N)")`, with N a number or a macro (`#define AL 1`,
  `#pragma pack(push, AL)`; Apple expands it): Apple packs the structs that follow (`sizeof` 5 for
  `{ char c; float a; }`); mslc keeps no pack state and refuses the pragma instead of dropping it. Only `pack()`,
  `pack(push)`, `pack(pop)` and `pack(show)` are accepted, since they set no alignment; a label
  (`pack(push, name)`, `pack(pop, name)`) is refused with the rest, which Apple accepts. Write
  `__attribute__((packed))`.

## A sample offset that is computed

A sample or sample_compare with an `int2` offset (`int3` on a `texture3d`) that is not a constant (a loop variable, a buffer value) moves the coordinate by the offset divided by the size of the level that is read, because Vulkan takes a constant offset only. Constant offsets (literals, `constant` or `constexpr` int vectors, `+ - *` of those) are `ConstOffset` and exact from -8 to 7. A constant outside that range that is not a literal keeps the computed path on a sample and the `Offset` operand on `gather`, though Vulkan does not guarantee it there; what Apple does out of range is not measured. A literal outside it is refused. An array's layer is never moved. A texture of one level, such as a shadow map, is exact. The level is the nearest one to `level(l)`, to the longer gradient of `gradient2d` or `gradient3d`, or, for implicit derivatives, to `OpImageQueryLod` (plus `bias`; such a sample takes explicit gradients of the unmoved coordinate, scaled by 2^bias), raised to `min_lod_clamp` and clamped to the image's levels. It can differ from the level sampled in these cases, and the offset is then off by the ratio of the sizes:

- A linear mip filter blends two levels with different sizes; only the nearer one gets the right offset.
- A sampler's `lod_clamp` is not applied to `level`, a gradient or `bias`, nor is a sampler's `mip_filter::none`, unless it is an embedded sampler named directly (one passed to a helper is not recognised).
- A gradient's lod is the implementation's approximation, which anisotropic filtering lowers.
- With a `bias` and an anisotropic sampler the scaled gradients also spread the taps by 2^bias, unlike an implicit sample.

Members of an array of vectors, vector `&`, `<<` and `/`, and swizzles of a constant are not folded, so such an offset is treated as computed.

## Vector function constants and derived float, half and vector constants: what the host and mslc lack (#515)

A vector function constant is reflected with a type such as `float4`, `component_spec_ids` (one SpecId per
component, `spec_id` being the first) and one `defined_spec_id`. The host fills scalars only, so darling-metal
reports a function that reads a vector one as unusable until it sets each listed SpecId from the component.

A float, half or vector constant derived from function constants is computed at run time, once at the start of
each function that reads it, so it cannot gate or size an array. Its initialiser takes operators, conversions,
constructors and `as_type`, not calls. In it an integer division or remainder by zero divides by one instead
(an ordinary run-time division is not guarded, and `INT_MIN / -1` is not here either), and a run-time index
outside a file-scope array or matrix reads its last element or column.
A scalar `bool`, `int` or `uint` derived constant stays an `OpSpecConstantOp` and is still refused when its
initialiser reads a float or a vector (`constant bool b = f > 1.0;`), which Metal accepts. Also refused: binding a
function constant or a constant derived from one to a `constant T &` parameter, and packed vector function
constants and derived constants, `constant int i = is_function_constant_defined(c);` (only a bool, float, half or
vector holds it), and binding a constant to a local reference (`constant int& r = n;`). Function constants as
binding indices and gates on `[[stage_in]]` members are not lowered. A gate on a parameter of a helper or function
template is accepted and dropped, like that parameter's other attributes, whatever constant it names. A computed
constant's values were not compared with Apple's GPU: the diffcheck hosts set no function constants.

## Structured bindings (#537): what is not lowered

`auto [a, b] = e;` and its `const`, `&`, `&&` and address-space forms take apart a struct, a C array, a
vector (by component) or a `metal::array` (into its one member, the C array), in a block, in the init statement
of `if`, `switch` and `for`, and in a range-based `for`. A copy of a C array that is const or in constant memory has
const elements, as in C++; Apple refuses the copy of one in constant memory (`auto [a, b] = kTable`, measured). A reference form names an address space, as measured on
Apple; `thread auto&& [a, b] = p` refers to `p`, there too. A plain reference
local (`auto& r = p`) is still accepted without one.

Refused:

- A matrix or scalar source (Apple refuses a matrix, measured), and tuple-like types of the program.
- A reference to the components of a vector lvalue.
- A struct with an anonymous union, or with a pointer, texture or sampler member.
  (Structured bindings only; see "Structs that hold textures, samplers or pointers" for other uses.)
- By reference, an array in device or constant memory (a member or an element) that is not a one-dimensional array
  of scalars, vectors or matrices. A by-value binding of the same struct is taken.
- A binding at program scope, a `static` or `constexpr` one, and a braced list as the source.
- `auto&` to a temporary.
- A C array that is a member of a temporary, by value (`auto [a, b] = make().arr;`): put the temporary in a local.
- A range-based for over a binding whose source's type the declarations do not give (the result of a call,
  or in a template a member of a parameter of dependent type, as for any range there).
- A reference binding to what a call returns by reference (a function, a method, an `operator[]` returning a
  const reference): mslc reads a returned reference as a value and has no address for it. A mutable
  `operator[]` that mslc can inline is bound to the referred object. Apple accepts `const thread auto&` on such a
  call and aliases it (measured).
- A reference binding to `c ? p : q`, `(p, q)` or `(p = q)`; Apple binds the chosen operand of `c ? p : q`
  (measured).
- An array binding is passed to a helper's pointer parameter no more than the member it names is, and a
  `metal::array` member bound through device or constant memory is not passed whole to a helper.
- `alignas` on a binding is accepted and not checked against the type's alignment.
- `decltype` of a binding is not lowered (Apple: `const uint` for a `const auto` one, measured).

## Parameter packs: what is not lowered (#552)

A function template takes one pack, its last template parameter, of types or of integers or bools, and at most one
function parameter pack, its last parameter. A pack is expanded in a call's or construction's arguments, a braced
list, a template argument list, the parameter list and the four parenthesised folds; `sizeof...` is its size.

Refused: packs of class templates, alias templates, member templates and entry-point templates; a pack that is not
last (so no two packs, and no expansion of packs of different lengths); an explicit specialization of a function
template with a pack; any other expansion (a lambda capture, a base list, an array bound written as
`T (&... a)[N]`); a fold whose operand has an operator outside parentheses, a cast followed by a unary operator
included; declaring the function pack's name in a `for`, `if` or `switch` header; more than 256 elements. Template
instantiation stops at depth 64, so a recursion over a longer pack is refused.

Also refused: a parameter other than the function parameter pack that names the template pack outside `sizeof...`
(`Two<Ts...> t`, `P<I...> p`), explicit arguments or not, since a pack is not deduced from inside a type. In a
template with a pack, a `<` opens an argument list only after the name of a template; after the name of a parameter,
of the function or a constant one of the template, it compares. Where the name can also be a value (a local, a
file-scope variable or an enumerator has it, or it is a member or in another scope than `metal`), a list with a comma
is refused if `...` follows in the statement, as in `g(s.m<1, 2>(xs)...)`; `s.template m<1, 2>(xs)...` is taken.
Parentheses right after such a `>` are read as a call's, so `N::f<uint>(xs + ...)`, which C++ refuses, is refused. So
is `count < 2u || lim > (xs + ...)` where a value and a template are both named `count`; `((xs + ...))` is taken.

Also refused in packs: a `device T &` or `threadgroup T &` parameter and a pointer to an atomic. An assignment
fold (`(s += ... += xs)`) is refused too. Compilers differ on `f(T, uint y = 0u)` beside `f(T, Ts...)` called
`f(1u)`: clang++ finds it ambiguous, g++ and mslc take the first; not measured on Apple.

## Pixel data types (MSL 2.7, #568)

`r8unorm<T>` to `rgb9e5<T>` are lowered as structs of their stored bits, so they have table 2.6's size and
alignment, sit in buffers, threadgroup and thread memory and structs, and copy bit for bit. As Apple has it
(measured on its GPU), wherever a value of the ALU type T is expected a pixel data type converts to T, a value
that converts to T converts to the pixel data type (also in `P(v)`, `{v}` and between two formats of one T),
`P()` and `{}` are zero bits, and two of one kind compare to one `bool`.

Refused, as by Apple: compound assignment, components (`.x`, `.r`, swizzles, `[]`), `p == v` with the value of
T on the right, another vector type, a list of components, an entry point's vertex output and a file-scope
constant of a pixel data type.

Accepted though Apple refuses it as ambiguous: `v == p` with a scalar `v` on the left of a one-channel type,
`1.0h == r8unorm<half>(v)`.

Refused though Apple compiles them: any T outside table 2.6 (`r8unorm<int>`, `r8unorm<half2>`,
`rgba8unorm<float>`, `r16unorm<half>`, `rgba16unorm<half4>`, `rgb10a2<float3>`, `rg11b10f<float4>` and so on)
and deducing T from a `device rgba8unorm<T> *` parameter. An overloaded function does not count a value of T as
fitting a parameter of a pixel data type: `f(P)` beside `f(int)` is refused for a `half4`, where `f(P(v))` works.

The values of loads and stores match Apple's for the inputs measured. A colour stored to `srgba8unorm` follows the
formula of 8.7.7, and Apple's may be one step off it near a tie (0.00499245 is 15.54 steps: Apple stores 15, mslc
16); 8.7.7 allows an error below one step. `srgba8unorm` decodes through a table of
multiples of 1/4095, as measured for all 256 bytes. `==` between two pixel data types compares the stored bits, so
snorm8 -128 and -127 are not equal, as on Apple. A load of an rg11b10f NaN keeps the field's mantissa bits in the float, where Apple gives
0x7fc00000.

## Constant evaluation of constexpr functions (#533)

Where the language needs a constant (an array length, a template argument, a case label, an enumerator,
`static_assert`, `if constexpr`, the initialiser of a constexpr variable or a program-scope constant, and a const
integer local that one of these reads), a call of a constexpr function is evaluated by an interpreter of its body
(`src/parser/constexpr_expr.cpp` and its neighbours), with the arithmetic of constant folding. Every other call runs,
so a recursive function called there, also in a const local that no constant reads, is refused.
It takes bool, integer, enum, half and float values. Refused where a constant is needed, though Apple accepts them:

- vectors, matrices, arrays, structs, pointers and references in a body, as a parameter or as the result, and member
  functions that are called on an object;
- builtin functions (`min`, `max`, `clamp`, `abs`, `as_type` and the rest) and `sizeof` of an expression in a body,
  also in the arm of a conditional that is not taken;
- a function template whose arguments are deduced (write them: `f<int>(x)`), also next to a plain function of the
  name; one with an explicit specialization; and one called from the constant expressions that a template's own
  instance reads;
- an unqualified call with an enum argument when a namespace declares another function of the name;
- among overloads, a call that none of them matches exactly, and a function whose parameters or arguments are also
  those of a standard library function visible beside it;
- a declaration in a switch body outside a block of its own;
- evaluation past 4194304 steps in the file, 512 active calls or 4000 nested levels.

A constexpr local or a program-scope constant with one of these forms (not one past a limit, which is an error) is
left to lowering, which runs the call in a local as before and refuses it at file scope. A folded constexpr local is
emitted as the constant, not as a call, so a float in it is rounded as constant folding rounds it, not as the device
would. A constexpr local whose call divides by zero, overflows, shifts out of range, narrows in braces or reaches a
function that is not constexpr is now an error.

A constexpr function is not checked against [dcl.constexpr] where it is declared: a body that can never be a
constant expression is accepted when it is only called at run time.

## A sample option held in a variable (#526)

`level l = level(2.0f); t.sample(s, c, l)` is refused, and so are `bias`, `gradient2d`, `gradient3d`, `gradientcube`
and `min_lod_clamp` variables and helper parameters: `sample` matches its options as written calls (MSL 6.13), and
none of these names is a declarable type. Declaring them needs built-in types that do not take the names from
user code (`level` is a common variable name). Write the option in the call.

## bfloat and its vectors are lowered in part (#521)

A `bfloat` is lowered as a struct of one `ushort`, and a `bfloatN` as an array of N of them, so it needs no
`SPV_KHR_bfloat16` and no float or vector instruction takes it by mistake. Arithmetic is done in float and rounded to
nearest even, which is correctly rounded for one `+ - * /`. It does not follow that a chain is: each operator rounds,
so `a * b + c` is not a fused `fma`. A float operation on bfloat subnormals is a float operation on float subnormals,
which a driver may flush to zero (the loads, stores and conversions work on bits and keep them).

A `bfloat` converts implicitly to `float`, and to `floatN` by replication; a `bfloatN` converts to nothing without a
constructor, such as `float3(x)` (MSL 2.24). A `bfloatN` constructor of several arguments takes no float or half
component, and a float or half does not splat into a `bfloatN`. Measured with Apple's compiler (Metal 4.0):
`bfloat3(float, float, float)`, `bfloat3(f)` with a float and `bfloat3 v = { f, f, f }` are refused, while
`bfloat3(int)`, `bfloat3(int, int, int)` and `bfloat3(bfloat2(float2), bfloat(float))` are accepted. Half components
and the half splat are refused by 2.24 and were not measured, nor were `bfloat3(float3)` and `(bfloat3)f`.

The relational functions (MSL 6.5: `isfinite`, `isinf`, `isnan`, `isnormal`, `isordered`, `isunordered`, `signbit`
and `select`) take a bfloat or bfloatN, and a float, half or integer beside a scalar bfloat. The specification lists no
bfloat for the common and math functions (6.3 and 6.6 say half or float). Measured with Apple's compiler (macOS 27.3):
a scalar `bfloat` converts to float for them, the `metal::fast` and `metal::precise` ones, `frexp`, `ilogb`, `ldexp`
and `sincos` included, and the result is a float; a `bfloatN` has no matching function; the geometric functions have
none for a scalar either. `abs`, `max`, `min`, `clamp`, `max3` and `median3` also have integer overloads: with no float
argument the call is ambiguous on Apple and mslc refuses it. Apple picks the integer overload, giving an int, for
`max(b, 1)` and `clamp(b, 0, 1)`; mslc refuses those too.

`simdgroup_bfloat8x8` is lowered like the float and half matrices. A product with a bfloat result stores its float sum
rounded toward zero, measured on an Apple M2.

Device, constant and threadgroup pointer parameters and pointer locals to `bfloat` and `bfloatN` are lowered.

Refused, each with a diagnostic:

- bfloat matrices other than the SIMD-group one (the specification defines only `halfnxm` and `floatnxm`; Apple also
  accepts `matrix<bfloat, C, R>`).
- A math or common function of a `bfloatN`, the SIMD-group and quad-group functions of a bfloat, and `modf` with a
  bfloat out parameter.
- A bfloat function constant, `numeric_limits<bfloat>`, a template constant parameter of the type and `as_type` of a
  bfloat vector.
- Not refused, though the call itself is: `sizeof` of such a call or constructor, as `sizeof(max(b, b))`,
  `sizeof(floor(b3))` or `sizeof(bfloat3(f))`.
- A `bfloatN` with a float or half scalar in an operator or in `sizeof`, since neither converts to `bfloat`.
- `float4x4 * bfloat`, and without a cast `int i = b`, `bool t = b` and `i += b`.
- A pointer cast with a bfloat pointee, a bfloat array in a struct in a buffer, a bfloat member of an anonymous union,
  a bfloat in stage input or output, texture element types and atomics (Apple declares `atomic<bfloat>`).

## References to arrays as parameters (#570)

`T (&a)[N]` (MSL 2.12.1.3 writes `const T (&a)[N]`; C++17 [dcl.ref]) is lowered as the pointer `T *a`: same binding, reflection and alignment, `sizeof(a)` is the array's, a
call checks that the argument is an array of N elements (a pointer, a pointer parameter and a `metal::array` are
not), and functions that differ only in N overload. An entry point
takes it in `device` and `constant` memory, with the attribute after the name, `T (&a [[buffer(0)]])[N]` (Apple refuses
it after the length); a helper also takes it in `thread` and `threadgroup` memory, with more than one dimension there.
A function template deduces a `[N]` written as a constant's name alone. Refused:

- arrays of more than one dimension in `device` or `constant` memory, and a `threadgroup` reference on an entry point;
- references to arrays of pointers, references, textures, samplers or `array<T, N>`, `(&a)[]`, `T (*a)[N]`, and an
  attribute inside a helper's `(&a ...)`;
- what the pointer form refuses as an argument: a `constant` array of the file to a `constant` parameter, an array
  member of a struct, `&a[0]`, and a kernel's `[[threadgroup(n)]]` argument;
- a row of a two-dimensional array or an array member of a struct as the argument;
- a length that names a template parameter other than alone in the only dimension: `(&b)[N + 1]` with N taken from
  another parameter, `(&m)[N][M]` and `(&m)[2][N]` with a deduced length;
- `template <typename T, int N>` over a two-dimensional array, `template <typename T, int N> f(thread T (&)[N])`
  beside `template <typename T> f(thread T &)`, and `(&)[N]` beside a template taking `(&)[3]`.

A template chosen by overload ranking for an array of another length is refused at the call, where Apple finds it not
viable.

`enum alignas(N)` stays refused: Apple rejects it ("'alignas' attribute cannot be applied to an enumeration", #500).
`__attribute__((aligned(N)))` on an enumeration works.

## A braced list that reads its own variable is refused (#582)

A local's braced list of more than one value (nested lists and designators counted) that names the variable, as
`P p = {x, p.a + 1u};` does, even inside `sizeof`: assign that element after the declaration. C++ reads the value
just stored; mslc stores the variable whole, after every element.

## Vertex and instance ids and bases (#530)

MSL 5.2.3.1 wants `[[vertex_id]]` and `[[base_vertex]]` of one type, and `[[instance_id]]` and `[[base_instance]]`
likewise. mslc does not check it, so a `uint` id beside a `ushort` base is accepted. What Apple's compiler does with
that was not measured.


## Array parameters of entry points (#545)

`T v[]` and `T v[4]` are lowered as `T *v` (C++17 [dcl.fct]/5), so `sizeof(v)` is 8. Apple's compiler (Metal 4.0)
refuses `T v[] [[buffer(n)]]` ("'buffer' attribute cannot be applied to types"), so portable sources write `T *v`;
its warning about `sizeof(v)` speaks of the pointer too. Refused: a parameter `v[2][3]` or `v[][3]`, which C++
accepts, with a message about an attribute; a named parameter whose type is itself an array (`float4[4] v`, or
through an alias), an array of textures or samplers, and an unnamed `constant float []` in an explicit instantiation,
which C++ accepts.

## Where a constexpr sampler's bias is refused (#569)

`bias(b)` (MSL 2.10) is added in the shader, as the Bias operand of `sample` and `sample_compare` where the derivatives
give the level; the reflection's sampler carries none. Refused, because MSL does not say whether the bias is added
there: a `level` or gradients at the call, a kernel or vertex function, `gather` and `gather_compare`,
`calculate_clamped_lod`, and a `coord::pixel` sampler. Nothing here is compared with Apple's GPU: support depends on the
GPU family, and the virtual GPU of the CI's Mac does not apply the bias at all.
Refused too: passing the sampler to a helper (also inside a struct), because a helper with a sampler parameter is one
function whatever it is given. A file-scope sampler named in a helper works, but not
in a function template, which reaches none.
With `mip_filter::none` every sample reads level 0, as MSL says; where `min_filter` and `mag_filter` differ, the bias can
still move the choice between them, which MSL does not settle.
The value is a number literal; MSL gives no range, and a Vulkan device clamps the sum
of the biases to `maxSamplerLodBias`. No GPU family without sampler bias support is detected.

## A literal NAN lane in a vector conversion to int is undefined on Apple (#506)

mslc converts every NaN to the integer 0 (MSL 8.6). Measured on an Apple GPU, the same in safe and fast math mode: a
NaN read from a buffer and a scalar literal `NAN` also give 0, but in `int4(float4(a, b, NAN, -3.5f))` the third lane
of thread n held n. Apple's value for that form is undefined, so `tests/diffcheck/kernel/float_to_int_nan.metal`
leaves it out.
