// Package kern provides the numeric kernels used by the model: a packed,
// cache-blocked, multi-threaded SGEMM with an AVX2/FMA micro-kernel, plus
// small vector helpers (Dot, Axpy). On CPUs without AVX2+FMA (or non-amd64
// builds) pure Go fallbacks are used.
package kern

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// UseSIMD reports whether the assembly kernels are active. It can be set
// to false (e.g. in benchmarks) to force the generic Go code path.
var UseSIMD = haveAsm

// Dot returns sum(x[i]*y[i]) for i < len(x). len(y) must be >= len(x).
func Dot(x, y []float32) float32 {
	_ = y[len(x)-1]
	if UseSIMD {
		return dotAVX(x, y)
	}
	return dotGeneric(x, y)
}

// Axpy computes y[i] += alpha*x[i] for i < len(x). len(y) must be >= len(x).
func Axpy(alpha float32, x, y []float32) {
	if len(x) == 0 {
		return
	}
	_ = y[len(x)-1]
	if UseSIMD {
		axpyAVX(alpha, x, y)
		return
	}
	axpyGeneric(alpha, x, y)
}

func dotGeneric(x, y []float32) float32 {
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(x); i += 4 {
		s0 += x[i] * y[i]
		s1 += x[i+1] * y[i+1]
		s2 += x[i+2] * y[i+2]
		s3 += x[i+3] * y[i+3]
	}
	for ; i < len(x); i++ {
		s0 += x[i] * y[i]
	}
	return s0 + s1 + s2 + s3
}

func axpyGeneric(alpha float32, x, y []float32) {
	y = y[:len(x)]
	for i, v := range x {
		y[i] += alpha * v
	}
}

// Workers is the number of goroutines used by parallel kernels.
var Workers = runtime.GOMAXPROCS(0)

// ParallelFor calls fn(i) for i in [0,n) using up to Workers goroutines.
// Work is handed out dynamically, so uneven task sizes balance well.
func ParallelFor(n int, fn func(i int)) {
	w := Workers
	if w > n {
		w = n
	}
	if w <= 1 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(w)
	for g := 0; g < w; g++ {
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1) - 1)
				if i >= n {
					return
				}
				fn(i)
			}
		}()
	}
	wg.Wait()
}

// SetThreads limits the number of OS threads running Go code and the
// number of kernel workers (n <= 0 keeps the default: all CPUs). Using
// fewer threads than CPUs lowers power draw and heat and keeps the desktop
// responsive during long training runs.
func SetThreads(n int) {
	if n <= 0 {
		return
	}
	runtime.GOMAXPROCS(n)
	Workers = n
}
