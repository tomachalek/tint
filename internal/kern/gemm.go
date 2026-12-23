package kern

import "sync"

// Blocking parameters. mr x nr is the register tile computed by the
// micro-kernel; kcBlk/mcBlk/ncBlk are chosen so that packed panels stay in
// L1/L2 cache.
const (
	mr    = 6
	nr    = 16
	kcBlk = 256
	mcBlk = 96  // multiple of mr
	ncBlk = 512 // multiple of nr
)

// Gemm computes C = op(A)*op(B) (+ C if accumulate) where op(A) is m x k,
// op(B) is k x n and C is m x n, all row-major with the given leading
// dimensions (row strides). If tA is true, A is stored as k x m (i.e. op(A)
// = A^T); likewise for tB. The work is spread over Workers goroutines.
func Gemm(tA, tB bool, m, n, k int, a []float32, lda int, b []float32, ldb int, c []float32, ldc int, accumulate bool) {
	gemm(tA, tB, m, n, k, a, lda, b, ldb, c, ldc, accumulate, true)
}

// GemmSerial is like Gemm but runs on the calling goroutine only. Use it
// when the caller already parallelises over independent products (e.g.
// attention heads).
func GemmSerial(tA, tB bool, m, n, k int, a []float32, lda int, b []float32, ldb int, c []float32, ldc int, accumulate bool) {
	gemm(tA, tB, m, n, k, a, lda, b, ldb, c, ldc, accumulate, false)
}

type tile struct{ i0, i1, j0, j1 int }

var bufPool = sync.Pool{New: func() any { s := make([]float32, 0, 64*1024); return &s }}

func getBuf(n int) *[]float32 {
	p := bufPool.Get().(*[]float32)
	if cap(*p) < n {
		*p = make([]float32, n)
	}
	*p = (*p)[:n]
	return p
}

func gemm(tA, tB bool, m, n, k int, a []float32, lda int, b []float32, ldb int, c []float32, ldc int, accumulate, parallel bool) {
	if m == 0 || n == 0 {
		return
	}
	if !accumulate {
		for i := 0; i < m; i++ {
			clear(c[i*ldc : i*ldc+n])
		}
	}
	if k == 0 {
		return
	}
	// Small problems: the packing overhead is not worth it.
	if m*n*k < 4096 {
		gemmNaive(tA, tB, m, n, k, a, lda, b, ldb, c, ldc)
		return
	}

	// Tiles over C. Each tile packs its own A and B panels (keeping them hot
	// in the local core's cache); B panels are re-packed per tile row,
	// which costs O(1/mcBlk) of the compute.
	var tiles []tile
	nc := ncBlk
	if parallel {
		// make sure there are enough tiles to keep all workers busy
		for nc > nr && ((m+mcBlk-1)/mcBlk)*((n+nc-1)/nc) < 2*Workers {
			nc /= 2
		}
		nc = (nc + nr - 1) / nr * nr
	}
	for i0 := 0; i0 < m; i0 += mcBlk {
		for j0 := 0; j0 < n; j0 += nc {
			tiles = append(tiles, tile{i0, min(i0+mcBlk, m), j0, min(j0+nc, n)})
		}
	}
	if parallel && len(tiles) > 1 {
		ParallelFor(len(tiles), func(i int) { gemmTile(tA, tB, tiles[i], k, a, lda, b, ldb, c, ldc) })
	} else {
		for _, t := range tiles {
			gemmTile(tA, tB, t, k, a, lda, b, ldb, c, ldc)
		}
	}
}

func gemmTile(tA, tB bool, t tile, k int, a []float32, lda int, b []float32, ldb int, c []float32, ldc int) {
	mb, nb := t.i1-t.i0, t.j1-t.j0
	mPanels := (mb + mr - 1) / mr
	nPanels := (nb + nr - 1) / nr
	kc := min(kcBlk, k)
	ap := getBuf(mPanels * mr * kc)
	bp := getBuf(nPanels * nr * kc)
	defer bufPool.Put(ap)
	defer bufPool.Put(bp)
	var tmp [mr * nr]float32

	for p0 := 0; p0 < k; p0 += kcBlk {
		kb := min(kcBlk, k-p0)
		packA(tA, a, lda, t.i0, mb, p0, kb, *ap)
		packB(tB, b, ldb, t.j0, nb, p0, kb, *bp)
		for ip := 0; ip < mPanels; ip++ {
			rows := min(mr, mb-ip*mr)
			apan := (*ap)[ip*mr*kb:]
			for jp := 0; jp < nPanels; jp++ {
				cols := min(nr, nb-jp*nr)
				bpan := (*bp)[jp*nr*kb:]
				ci := (t.i0+ip*mr)*ldc + t.j0 + jp*nr
				if rows == mr && cols == nr {
					microKernel(kb, apan, bpan, c[ci:], ldc)
					continue
				}
				clear(tmp[:])
				microKernel(kb, apan, bpan, tmp[:], nr)
				for r := 0; r < rows; r++ {
					row := c[ci+r*ldc : ci+r*ldc+cols]
					for j := range row {
						row[j] += tmp[r*nr+j]
					}
				}
			}
		}
	}
}

// packA writes rows [i0,i0+mb) x cols [p0,p0+kb) of op(A) into panels of mr
// rows: dst[panel][p][r]. Rows beyond mb are zero padded.
func packA(tA bool, a []float32, lda, i0, mb, p0, kb int, dst []float32) {
	for ip := 0; ip*mr < mb; ip++ {
		pan := dst[ip*mr*kb : (ip+1)*mr*kb]
		rows := min(mr, mb-ip*mr)
		if rows < mr {
			clear(pan)
		}
		ib := i0 + ip*mr
		if tA {
			// op(A) rows are columns of A: read contiguous row segments.
			for p := 0; p < kb; p++ {
				copy(pan[p*mr:p*mr+rows], a[(p0+p)*lda+ib:(p0+p)*lda+ib+rows])
			}
			continue
		}
		for r := 0; r < rows; r++ {
			src := a[(ib+r)*lda+p0 : (ib+r)*lda+p0+kb]
			for p, v := range src {
				pan[p*mr+r] = v
			}
		}
	}
}

// packB writes rows [p0,p0+kb) x cols [j0,j0+nb) of op(B) into panels of nr
// columns: dst[panel][p][j]. Columns beyond nb are zero padded.
func packB(tB bool, b []float32, ldb, j0, nb, p0, kb int, dst []float32) {
	for jp := 0; jp*nr < nb; jp++ {
		pan := dst[jp*nr*kb : (jp+1)*nr*kb]
		cols := min(nr, nb-jp*nr)
		if cols < nr {
			clear(pan)
		}
		jb := j0 + jp*nr
		if tB {
			for j := 0; j < cols; j++ {
				src := b[(jb+j)*ldb+p0 : (jb+j)*ldb+p0+kb]
				for p, v := range src {
					pan[p*nr+j] = v
				}
			}
		} else {
			for p := 0; p < kb; p++ {
				copy(pan[p*nr:p*nr+cols], b[(p0+p)*ldb+jb:(p0+p)*ldb+jb+cols])
			}
		}
	}
}

func microKernel(kc int, a, b, c []float32, ldc int) {
	if UseSIMD {
		// Bounds are guaranteed by the packing code; check the extremes
		// once so a bug panics instead of corrupting memory.
		_ = a[kc*mr-1]
		_ = b[kc*nr-1]
		_ = c[(mr-1)*ldc+nr-1]
		gemmKernelAVX(kc, &a[0], &b[0], &c[0], ldc)
		return
	}
	microKernelGeneric(kc, a, b, c, ldc)
}

func microKernelGeneric(kc int, a, b, c []float32, ldc int) {
	var acc [mr * nr]float32
	for p := 0; p < kc; p++ {
		ap := a[p*mr : p*mr+mr]
		bp := b[p*nr : p*nr+nr]
		for r := 0; r < mr; r++ {
			av := ap[r]
			row := acc[r*nr : r*nr+nr]
			for j := range row {
				row[j] += av * bp[j]
			}
		}
	}
	for r := 0; r < mr; r++ {
		row := c[r*ldc : r*ldc+nr]
		for j := range row {
			row[j] += acc[r*nr+j]
		}
	}
}

// gemmNaive is the reference implementation (accumulating into C).
func gemmNaive(tA, tB bool, m, n, k int, a []float32, lda int, b []float32, ldb int, c []float32, ldc int) {
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float32
			for p := 0; p < k; p++ {
				var av, bv float32
				if tA {
					av = a[p*lda+i]
				} else {
					av = a[i*lda+p]
				}
				if tB {
					bv = b[j*ldb+p]
				} else {
					bv = b[p*ldb+j]
				}
				s += av * bv
			}
			c[i*ldc+j] += s
		}
	}
}
