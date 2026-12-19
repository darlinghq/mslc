// Array typedefs as struct fields, as arrays of themselves, as locals and as a helper parameter, read and written
// through buffers so the strides and offsets mslc gives them are compared with Apple's by the values that come
// back. Every leaf is a uint: a float would let a NaN pass a tolerance check.
#include <metal_stdlib>
using namespace metal;
// RUN: grid=16 local=16 seed=11 cases=2 elems=16

typedef uint Pair[2];
typedef uint3 Wide[2];
typedef Pair Rows[3];
typedef struct alignas(16) Cell { uint a; } Cells[2];

struct SP { uint n; Pair p; uint m; };
struct SW { uint n; Wide w[2]; uint m; };
struct SR { Rows r; Pair a, b[2]; };
struct SC { uint n; Cells c; };

static void bump(Pair p) { p[1] += 7u; }
static uint corner(Rows r) { return r[2][1]; }

kernel void typedef_array_layout(
	device const SP *inP [[buffer(0)]], device SP *outP [[buffer(1)]],
	device const SW *inW [[buffer(2)]], device SW *outW [[buffer(3)]],
	device const SR *inR [[buffer(4)]], device SR *outR [[buffer(5)]],
	device const SC *inC [[buffer(6)]], device SC *outC [[buffer(7)]],
	device uint *sizes [[buffer(8)]],
	uint i [[thread_position_in_grid]])
{
	Pair local = { inP[i].p[0], inP[i].p[1] };
	bump(local);
	outP[i].n = inP[i].n + 1u;
	outP[i].p[0] = local[1];
	outP[i].p[1] = local[0] + 2u;
	outP[i].m = inP[i].m + 3u;

	outW[i].n = inW[i].n + 4u;
	outW[i].w[0][0] = inW[i].w[1][1] + uint3(5u);
	outW[i].w[0][1] = inW[i].w[1][0];
	outW[i].w[1][0] = inW[i].w[0][1].zyx;
	outW[i].w[1][1] = inW[i].w[0][0] + uint3(6u, 7u, 8u);
	outW[i].m = inW[i].m + 9u;

	Rows rows = { { inR[i].r[0][0], inR[i].r[0][1] }, { inR[i].r[1][0], inR[i].r[1][1] },
		{ inR[i].r[2][0], inR[i].r[2][1] } };
	Pair grid[] = { { 10u, 11u }, { 12u, 13u } };
	outR[i].r[0][0] = corner(rows);
	outR[i].r[0][1] = rows[1][0] + grid[1][0];
	outR[i].r[1][0] = rows[0][1];
	outR[i].r[1][1] = rows[0][0] + grid[0][1];
	outR[i].r[2][0] = rows[1][1];
	outR[i].r[2][1] = rows[2][0] + 14u;
	outR[i].a[0] = inR[i].b[1][1];
	outR[i].a[1] = inR[i].b[0][0] + 15u;
	outR[i].b[0][0] = inR[i].a[1];
	outR[i].b[0][1] = inR[i].b[1][0];
	outR[i].b[1][0] = inR[i].b[0][1] + 16u;
	outR[i].b[1][1] = inR[i].a[0];

	outC[i].n = inC[i].n + 17u;
	outC[i].c[0].a = inC[i].c[1].a;
	outC[i].c[1].a = inC[i].c[0].a + 18u;

	sizes[i] = uint(sizeof(SP)) + (uint(sizeof(SW)) << 8) + (uint(sizeof(SR)) << 16) + (uint(sizeof(Cells)) << 24)
		+ uint(sizeof(grid));
}
