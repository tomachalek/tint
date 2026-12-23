package kern

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func randSlice(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = r.Float32()*2 - 1
	}
	return s
}

func maxRelErr(a, b []float32) float64 {
	var m float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		d /= math.Max(1, math.Abs(float64(b[i])))
		m = math.Max(m, d)
	}
	return m
}

func forEachImpl(t *testing.T, fn func(t *testing.T)) {
	impls := []bool{false}
	if haveAsm {
		impls = append(impls, true)
	}
	saved := UseSIMD
	defer func() { UseSIMD = saved }()
	for _, simd := range impls {
		UseSIMD = simd
		t.Run(fmt.Sprintf("simd=%v", simd), fn)
	}
}

func TestDotAxpy(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	forEachImpl(t, func(t *testing.T) {
		for _, n := range []int{1, 3, 8, 31, 32, 33, 64, 100, 1000} {
			x, y := randSlice(r, n), randSlice(r, n)
			var want float64
			for i := range x {
				want += float64(x[i]) * float64(y[i])
			}
			if got := Dot(x, y); math.Abs(float64(got)-want) > 1e-4*math.Max(1, math.Abs(want)) {
				t.Fatalf("Dot n=%d: got %v want %v", n, got, want)
			}
			y2 := append([]float32(nil), y...)
			Axpy(0.5, x, y2)
			for i := range y2 {
				if d := y2[i] - (y[i] + 0.5*x[i]); d > 1e-6 || d < -1e-6 {
					t.Fatalf("Axpy n=%d i=%d: got %v", n, i, y2[i])
				}
			}
		}
	})
}

func TestGemm(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	shapes := [][3]int{{1, 1, 1}, {5, 7, 3}, {6, 16, 10}, {13, 33, 17}, {64, 64, 64},
		{97, 130, 300}, {200, 513, 257}, {128, 128, 64}, {7, 1000, 9}}
	forEachImpl(t, func(t *testing.T) {
		for _, s := range shapes {
			m, n, k := s[0], s[1], s[2]
			for _, tA := range []bool{false, true} {
				for _, tB := range []bool{false, true} {
					for _, acc := range []bool{false, true} {
						lda, ldb, ldc := k+3, n+1, n+5
						if tA {
							lda = m + 2
						}
						if tB {
							ldb = k + 4
						}
						arows, brows := m, k
						if tA {
							arows = k
						}
						if tB {
							brows = n
						}
						a := randSlice(r, arows*lda)
						b := randSlice(r, brows*ldb)
						c := randSlice(r, m*ldc)
						want := append([]float32(nil), c...)
						if !acc {
							for i := 0; i < m; i++ {
								clear(want[i*ldc : i*ldc+n])
							}
						}
						gemmNaive(tA, tB, m, n, k, a, lda, b, ldb, want, ldc)
						got := append([]float32(nil), c...)
						Gemm(tA, tB, m, n, k, a, lda, b, ldb, got, ldc, acc)
						if e := maxRelErr(got, want); e > 1e-4 {
							t.Fatalf("Gemm m=%d n=%d k=%d tA=%v tB=%v acc=%v: rel err %g", m, n, k, tA, tB, acc, e)
						}
						got2 := append([]float32(nil), c...)
						GemmSerial(tA, tB, m, n, k, a, lda, b, ldb, got2, ldc, acc)
						if e := maxRelErr(got2, want); e > 1e-4 {
							t.Fatalf("GemmSerial m=%d n=%d k=%d: rel err %g", m, n, k, e)
						}
					}
				}
			}
		}
	})
}

func benchGemm(b *testing.B, simd bool, m, n, k int, tA, tB bool) {
	saved := UseSIMD
	UseSIMD = simd && haveAsm
	defer func() { UseSIMD = saved }()
	r := rand.New(rand.NewPCG(5, 6))
	a, bb, c := randSlice(r, m*k), randSlice(r, k*n), make([]float32, m*n)
	lda, ldb := k, n
	if tA {
		lda = m
	}
	if tB {
		ldb = k
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Gemm(tA, tB, m, n, k, a, lda, bb, ldb, c, n, false)
	}
	b.ReportMetric(2*float64(m)*float64(n)*float64(k)*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
}

// Shapes typical for the "small" model: B*T=2048 rows, C=256.
func BenchmarkGemmQKV_SIMD(b *testing.B)    { benchGemm(b, true, 2048, 768, 256, false, true) }
func BenchmarkGemmQKV_Generic(b *testing.B) { benchGemm(b, false, 2048, 768, 256, false, true) }
func BenchmarkGemmDW_SIMD(b *testing.B)     { benchGemm(b, true, 768, 256, 2048, true, false) }
func BenchmarkGemmLogits_SIMD(b *testing.B) { benchGemm(b, true, 2048, 4096, 256, false, true) }
func BenchmarkGemm1024_SIMD(b *testing.B)   { benchGemm(b, true, 1024, 1024, 1024, false, false) }
