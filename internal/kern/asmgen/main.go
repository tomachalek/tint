// Command asmgen generates the AVX2/FMA assembly kernels for package kern
// using avo (github.com/mmcloughlin/avo).
//
// Run via `go generate ./internal/kern`.
package main

import (
	"fmt"

	. "github.com/mmcloughlin/avo/build"
	. "github.com/mmcloughlin/avo/operand"
	. "github.com/mmcloughlin/avo/reg"
)

const (
	mr = 6  // micro-kernel rows
	nr = 16 // micro-kernel cols (2 YMM registers)
)

func main() {
	Package("tint/internal/kern")
	ConstraintExpr("amd64")
	genMicroKernel()
	genDot()
	genAxpy()
	Generate()
}

// genMicroKernel emits gemmKernelAVX(kc, a, b, c, ldc):
//
//	C[0:6, 0:16] += Apanel[kc x 6]^T * Bpanel[kc x 16]
//
// Apanel is packed so that for each k the 6 row values are contiguous;
// Bpanel is packed so that for each k the 16 column values are contiguous.
// ldc is the row stride of C in elements.
func genMicroKernel() {
	TEXT("gemmKernelAVX", NOSPLIT, "func(kc int, a, b, c *float32, ldc int)")
	Doc(fmt.Sprintf("gemmKernelAVX computes a %dx%d block C += A*B using AVX2 FMA.", mr, nr))
	kc := Load(Param("kc"), GP64())
	a := Load(Param("a"), GP64())
	b := Load(Param("b"), GP64())
	c := Load(Param("c"), GP64())
	ldc := Load(Param("ldc"), GP64())

	acc := make([]VecVirtual, 2*mr)
	for i := range acc {
		acc[i] = YMM()
		VXORPS(acc[i], acc[i], acc[i])
	}
	b0, b1 := YMM(), YMM()

	Label("kloop")
	CMPQ(kc, U32(0))
	JE(LabelRef("store"))
	VMOVUPS(Mem{Base: b}, b0)
	VMOVUPS(Mem{Base: b, Disp: 32}, b1)
	for i := 0; i < mr; i++ {
		t := YMM()
		VBROADCASTSS(Mem{Base: a, Disp: 4 * i}, t)
		VFMADD231PS(b0, t, acc[2*i])
		VFMADD231PS(b1, t, acc[2*i+1])
	}
	ADDQ(U32(4*mr), a)
	ADDQ(U32(4*nr), b)
	DECQ(kc)
	JMP(LabelRef("kloop"))

	Label("store")
	SHLQ(U8(2), ldc) // elements -> bytes
	for i := 0; i < mr; i++ {
		VADDPS(Mem{Base: c}, acc[2*i], acc[2*i])
		VMOVUPS(acc[2*i], Mem{Base: c})
		VADDPS(Mem{Base: c, Disp: 32}, acc[2*i+1], acc[2*i+1])
		VMOVUPS(acc[2*i+1], Mem{Base: c, Disp: 32})
		if i < mr-1 {
			ADDQ(ldc, c)
		}
	}
	VZEROUPPER()
	RET()
}

// genDot emits dotAVX(x, y []float32) float32; len(y) must be >= len(x).
func genDot() {
	const unroll = 4
	TEXT("dotAVX", NOSPLIT, "func(x, y []float32) float32")
	Doc("dotAVX returns sum(x[i]*y[i]) for i < len(x).")
	x := Mem{Base: Load(Param("x").Base(), GP64())}
	y := Mem{Base: Load(Param("y").Base(), GP64())}
	n := Load(Param("x").Len(), GP64())

	acc := make([]VecVirtual, unroll)
	for i := range acc {
		acc[i] = YMM()
		VXORPS(acc[i], acc[i], acc[i])
	}
	Label("dblock")
	CMPQ(n, U32(8*unroll))
	JL(LabelRef("dtail"))
	for i := 0; i < unroll; i++ {
		t := YMM()
		VMOVUPS(x.Offset(32*i), t)
		VFMADD231PS(y.Offset(32*i), t, acc[i])
	}
	ADDQ(U32(32*unroll), x.Base)
	ADDQ(U32(32*unroll), y.Base)
	SUBQ(U32(8*unroll), n)
	JMP(LabelRef("dblock"))

	Label("dtail")
	tail := XMM()
	VXORPS(tail, tail, tail)
	Label("dtailloop")
	CMPQ(n, U32(0))
	JE(LabelRef("dreduce"))
	xt := XMM()
	VMOVSS(x, xt)
	VFMADD231SS(y, xt, tail)
	ADDQ(U32(4), x.Base)
	ADDQ(U32(4), y.Base)
	DECQ(n)
	JMP(LabelRef("dtailloop"))

	Label("dreduce")
	for i := 1; i < unroll; i++ {
		VADDPS(acc[0], acc[i], acc[0])
	}
	res := acc[0].AsX()
	top := XMM()
	VEXTRACTF128(U8(1), acc[0], top)
	VADDPS(res, top, res)
	VADDPS(res, tail, res)
	VHADDPS(res, res, res)
	VHADDPS(res, res, res)
	VZEROUPPER()
	Store(res, ReturnIndex(0))
	RET()
}

// genAxpy emits axpyAVX(alpha float32, x, y []float32): y[i] += alpha*x[i]
// for i < len(x); len(y) must be >= len(x).
func genAxpy() {
	const unroll = 4
	TEXT("axpyAVX", NOSPLIT, "func(alpha float32, x, y []float32)")
	Doc("axpyAVX computes y[i] += alpha*x[i] for i < len(x).")
	alpha := Load(Param("alpha"), XMM())
	x := Mem{Base: Load(Param("x").Base(), GP64())}
	y := Mem{Base: Load(Param("y").Base(), GP64())}
	n := Load(Param("x").Len(), GP64())

	av := YMM()
	VBROADCASTSS(alpha, av)
	Label("ablock")
	CMPQ(n, U32(8*unroll))
	JL(LabelRef("atail"))
	for i := 0; i < unroll; i++ {
		t := YMM()
		VMOVUPS(y.Offset(32*i), t)
		VFMADD231PS(x.Offset(32*i), av, t)
		VMOVUPS(t, y.Offset(32*i))
	}
	ADDQ(U32(32*unroll), x.Base)
	ADDQ(U32(32*unroll), y.Base)
	SUBQ(U32(8*unroll), n)
	JMP(LabelRef("ablock"))

	Label("atail")
	CMPQ(n, U32(0))
	JE(LabelRef("adone"))
	t := XMM()
	VMOVSS(y, t)
	VFMADD231SS(x, alpha, t)
	VMOVSS(t, y)
	ADDQ(U32(4), x.Base)
	ADDQ(U32(4), y.Base)
	DECQ(n)
	JMP(LabelRef("atail"))

	Label("adone")
	VZEROUPPER()
	RET()
}
