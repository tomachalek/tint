//go:build cuda

package gpu

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"tint/internal/kern"
)

func open(t testing.TB) *Device {
	t.Helper()
	d, err := Open()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(d.Close)
	return d
}

func randSlice(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

func upload(t testing.TB, d *Device, s []float32) *Buf {
	t.Helper()
	b, err := d.Alloc(len(s))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Free)
	if err := b.Upload(s); err != nil {
		t.Fatal(err)
	}
	return b
}

// TestGemmMatchesCPU checks every transpose/accumulate combination, odd
// shapes and padded strides against the CPU kernel.
func TestGemmMatchesCPU(t *testing.T) {
	d := open(t)
	t.Logf("device: %s, %.1f GB", d.Name(), float64(d.Memory())/(1<<30))
	r := rand.New(rand.NewPCG(1, 2))
	shapes := [][3]int{{1, 1, 1}, {7, 13, 5}, {64, 48, 32}, {130, 257, 99}, {512, 384, 1536}}
	for _, tf32 := range []bool{false, true} {
		if err := d.SetTF32(tf32); err != nil {
			t.Fatal(err)
		}
		// TF32 rounds inputs to 10 mantissa bits: relative error ~1e-3
		tol := 1e-4
		if tf32 {
			tol = 5e-3
		}
		for _, sh := range shapes {
			for v := 0; v < 8; v++ {
				tA, tB, acc := v&1 != 0, v&2 != 0, v&4 != 0
				m, n, k := sh[0], sh[1], sh[2]
				name := fmt.Sprintf("tf32=%v/%dx%dx%d/tA=%v,tB=%v,acc=%v", tf32, m, n, k, tA, tB, acc)
				// row-major op(A) is m×k; stored as k×m when transposed
				ar, ac := m, k
				if tA {
					ar, ac = k, m
				}
				br, bc := k, n
				if tB {
					br, bc = n, k
				}
				lda, ldb, ldc := ac+3, bc+1, n+2 // padded strides
				a := randSlice(r, ar*lda)
				b := randSlice(r, br*ldb)
				c0 := randSlice(r, m*ldc)

				want := append([]float32(nil), c0...)
				kern.GemmSerial(tA, tB, m, n, k, a, lda, b, ldb, want, ldc, acc)

				ga, gb, gc := upload(t, d, a), upload(t, d, b), upload(t, d, c0)
				if err := d.Gemm(tA, tB, m, n, k, ga, lda, gb, ldb, gc, ldc, acc); err != nil {
					t.Fatal(err)
				}
				got := make([]float32, len(c0))
				if err := gc.Download(got); err != nil {
					t.Fatal(err)
				}
				// error relative to the magnitude of a dot product of length k
				scale := math.Sqrt(float64(k)) + 1
				for i := 0; i < m; i++ {
					for j := 0; j < ldc; j++ {
						x, y := got[i*ldc+j], want[i*ldc+j]
						if j >= n {
							if x != c0[i*ldc+j] {
								t.Fatalf("%s: padding at (%d,%d) overwritten", name, i, j)
							}
							continue
						}
						if diff := math.Abs(float64(x - y)); diff > tol*scale {
							t.Fatalf("%s: C[%d,%d] = %g, CPU %g (diff %g)", name, i, j, x, y, diff)
						}
					}
				}
			}
		}
	}
}

func TestSlice(t *testing.T) {
	d := open(t)
	b := upload(t, d, []float32{1, 2, 3, 4, 5, 6})
	got := make([]float32, 2)
	if err := b.Slice(3, 2).Download(got); err != nil {
		t.Fatal(err)
	}
	if got[0] != 4 || got[1] != 5 {
		t.Fatalf("slice download: %v", got)
	}
}

// Shapes of the matrix products in one training step of the "base" preset
// (batch 32 × ctx 128 = 4096 rows, dim 384, FFN 1536, vocab 4096).
var benchShapes = []struct {
	name    string
	m, n, k int
}{
	{"qkv_4096x1152x384", 4096, 1152, 384},
	{"mlp_up_4096x1536x384", 4096, 1536, 384},
	{"mlp_down_4096x384x1536", 4096, 384, 1536},
	{"logits_4096x4096x384", 4096, 4096, 384},
}

func gflops(b *testing.B, m, n, k int) {
	b.ReportMetric(2*float64(m)*float64(n)*float64(k)*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
}

func BenchmarkGemm(b *testing.B) {
	r := rand.New(rand.NewPCG(3, 4))
	for _, s := range benchShapes {
		a := randSlice(r, s.m*s.k)
		bm := randSlice(r, s.k*s.n)
		c := make([]float32, s.m*s.n)
		b.Run("cpu/"+s.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				kern.Gemm(false, false, s.m, s.n, s.k, a, s.k, bm, s.n, c, s.n, false)
			}
			gflops(b, s.m, s.n, s.k)
		})
		for _, tf32 := range []bool{false, true} {
			mode := "gpu-fp32"
			if tf32 {
				mode = "gpu-tf32"
			}
			b.Run(mode+"/"+s.name, func(b *testing.B) {
				d := open(b)
				if err := d.SetTF32(tf32); err != nil {
					b.Fatal(err)
				}
				ga, gb, gc := upload(b, d, a), upload(b, d, bm), upload(b, d, c)
				d.Sync()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := d.Gemm(false, false, s.m, s.n, s.k, ga, s.k, gb, s.n, gc, s.n, false); err != nil {
						b.Fatal(err)
					}
				}
				if err := d.Sync(); err != nil {
					b.Fatal(err)
				}
				gflops(b, s.m, s.n, s.k)
			})
		}
	}
}

// BenchmarkUpload measures host→GPU copy speed for one weight-sized matrix,
// to show why data must stay on the GPU between operations.
func BenchmarkUpload(b *testing.B) {
	d := open(b)
	s := make([]float32, 4096*1536)
	g := upload(b, d, s)
	b.SetBytes(int64(len(s) * 4))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := g.Upload(s); err != nil {
			b.Fatal(err)
		}
	}
}
