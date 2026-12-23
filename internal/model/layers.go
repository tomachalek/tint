package model

import (
	"math"
	"sync"

	"tint/internal/kern"
)

// Shapes follow llm.c: N = B*T rows, activations row-major [N, C].

// parallelRows runs fn over [0,n) split into contiguous chunks.
func parallelRows(n int, fn func(lo, hi int)) {
	chunks := min(n, kern.Workers*4)
	if chunks <= 1 {
		fn(0, n)
		return
	}
	kern.ParallelFor(chunks, func(i int) {
		lo, hi := i*n/chunks, (i+1)*n/chunks
		if lo < hi {
			fn(lo, hi)
		}
	})
}

func encoderForward(out []float32, inp []int32, wte, wpe []float32, B, T, C int) {
	parallelRows(B*T, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			t := r % T
			o := out[r*C : r*C+C]
			e := wte[int(inp[r])*C:]
			p := wpe[t*C:]
			for i := range o {
				o[i] = e[i] + p[i]
			}
		}
	})
}

func encoderBackward(dwte, dwpe, dout []float32, inp []int32, B, T, C int) {
	for r := 0; r < B*T; r++ {
		t := r % T
		d := dout[r*C : r*C+C]
		kern.Axpy(1, d, dwte[int(inp[r])*C:])
		kern.Axpy(1, d, dwpe[t*C:])
	}
}

const lnEps = 1e-5

func layernormForward(out, mean, rstd, inp, w, b []float32, N, C int) {
	parallelRows(N, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			x := inp[r*C : r*C+C]
			var m float32
			for _, v := range x {
				m += v
			}
			m /= float32(C)
			var v2 float32
			for _, v := range x {
				d := v - m
				v2 += d * d
			}
			s := float32(1 / math.Sqrt(float64(v2/float32(C))+lnEps))
			o := out[r*C : r*C+C]
			for i, v := range x {
				o[i] = (v-m)*s*w[i] + b[i]
			}
			mean[r], rstd[r] = m, s
		}
	})
}

// partials gives each parallel chunk its own accumulation buffers for
// parameter gradients, which are summed at the end.
type partials struct {
	mu   sync.Mutex
	bufs [][]float32
}

func (p *partials) get(n int) []float32 {
	p.mu.Lock()
	defer p.mu.Unlock()
	b := make([]float32, n)
	p.bufs = append(p.bufs, b)
	return b
}

func (p *partials) sumInto(dst ...[]float32) {
	off := 0
	for _, d := range dst {
		for _, b := range p.bufs {
			kern.Axpy(1, b[off:off+len(d)], d)
		}
		off += len(d)
	}
}

func layernormBackward(dinp, dw, db, dout, inp, w, mean, rstd []float32, N, C int) {
	var parts partials
	parallelRows(N, func(lo, hi int) {
		acc := parts.get(2 * C)
		pdw, pdb := acc[:C], acc[C:]
		for r := lo; r < hi; r++ {
			x := inp[r*C : r*C+C]
			d := dout[r*C : r*C+C]
			m, s := mean[r], rstd[r]
			var dnMean, dnNormMean float32
			for i := range x {
				norm := (x[i] - m) * s
				dn := w[i] * d[i]
				dnMean += dn
				dnNormMean += dn * norm
			}
			dnMean /= float32(C)
			dnNormMean /= float32(C)
			di := dinp[r*C : r*C+C]
			for i := range x {
				norm := (x[i] - m) * s
				dn := w[i] * d[i]
				pdb[i] += d[i]
				pdw[i] += norm * d[i]
				di[i] += (dn - dnMean - norm*dnNormMean) * s
			}
		}
	})
	parts.sumInto(dw, db)
}

// matmulForward: out[N,OC] = inp[N,IC] @ w[OC,IC]^T + b.
func matmulForward(out, inp, w, b []float32, N, IC, OC int) {
	kern.Gemm(false, true, N, OC, IC, inp, IC, w, IC, out, OC, false)
	if b != nil {
		parallelRows(N, func(lo, hi int) {
			for r := lo; r < hi; r++ {
				kern.Axpy(1, b, out[r*OC:r*OC+OC])
			}
		})
	}
}

// matmulBackward accumulates dinp, dw, db.
func matmulBackward(dinp, dw, db, dout, inp, w []float32, N, IC, OC int) {
	kern.Gemm(false, false, N, IC, OC, dout, OC, w, IC, dinp, IC, true)
	kern.Gemm(true, false, OC, IC, N, dout, OC, inp, IC, dw, IC, true)
	if db != nil {
		const blk = 64
		nb := (OC + blk - 1) / blk
		kern.ParallelFor(nb, func(j int) {
			lo, hi := j*blk, min((j+1)*blk, OC)
			seg := db[lo:hi]
			for r := 0; r < N; r++ {
				kern.Axpy(1, dout[r*OC+lo:r*OC+hi], seg)
			}
		})
	}
}

// attentionForward computes causal multi-head self-attention.
// qkv is [B,T,3C] (q | k | v), out is [B,T,C], att is [B,H,T,T] and receives
// the attention probabilities. headMask (optional, len H) zeroes the output
// of masked heads (ablation).
func attentionForward(out, att, qkv []float32, B, T, C, H int, headMask []bool) {
	hs := C / H
	scale := float32(1 / math.Sqrt(float64(hs)))
	C3 := 3 * C
	kern.ParallelFor(B*H, func(bh int) {
		b, h := bh/H, bh%H
		q := qkv[b*T*C3+h*hs:]
		k := qkv[b*T*C3+C+h*hs:]
		v := qkv[b*T*C3+2*C+h*hs:]
		p := att[bh*T*T : (bh+1)*T*T]
		y := out[b*T*C+h*hs:]
		if headMask != nil && headMask[h] {
			clear(p)
			for t := 0; t < T; t++ {
				clear(y[t*C : t*C+hs])
			}
			return
		}
		kern.GemmSerial(false, true, T, T, hs, q, C3, k, C3, p, T, false)
		for t := 0; t < T; t++ {
			row := p[t*T : t*T+T]
			mx := float32(math.Inf(-1))
			for t2 := 0; t2 <= t; t2++ {
				row[t2] *= scale
				mx = max(mx, row[t2])
			}
			var sum float32
			for t2 := 0; t2 <= t; t2++ {
				e := float32(math.Exp(float64(row[t2] - mx)))
				row[t2] = e
				sum += e
			}
			inv := 1 / sum
			for t2 := 0; t2 <= t; t2++ {
				row[t2] *= inv
			}
			clear(row[t+1:])
		}
		kern.GemmSerial(false, false, T, hs, T, p, T, v, C3, y, C, false)
	})
}

var scratchPool sync.Pool

func getScratch(n int) *[]float32 {
	if p, ok := scratchPool.Get().(*[]float32); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p
	}
	s := make([]float32, n)
	return &s
}

// attentionBackward accumulates dqkv given dout ([B,T,C]).
func attentionBackward(dqkv, dout, qkv, att []float32, B, T, C, H int, headMask []bool) {
	hs := C / H
	scale := float32(1 / math.Sqrt(float64(hs)))
	C3 := 3 * C
	kern.ParallelFor(B*H, func(bh int) {
		b, h := bh/H, bh%H
		if headMask != nil && headMask[h] {
			return
		}
		base := b*T*C3 + h*hs
		q, k, v := qkv[base:], qkv[base+C:], qkv[base+2*C:]
		dq, dk, dv := dqkv[base:], dqkv[base+C:], dqkv[base+2*C:]
		p := att[bh*T*T : (bh+1)*T*T]
		dy := dout[b*T*C+h*hs:]
		sp := getScratch(T * T)
		defer scratchPool.Put(sp)
		dp := *sp
		// dP = dY V^T ; dV += P^T dY
		kern.GemmSerial(false, true, T, T, hs, dy, C, v, C3, dp, T, false)
		kern.GemmSerial(true, false, T, hs, T, p, T, dy, C, dv, C3, true)
		// softmax backward (in place): dS = P * (dP - sum(P*dP)) * scale
		for t := 0; t < T; t++ {
			pr := p[t*T : t*T+t+1]
			dr := dp[t*T : t*T+T]
			dot := kern.Dot(pr, dr)
			for t2 := 0; t2 <= t; t2++ {
				dr[t2] = pr[t2] * (dr[t2] - dot) * scale
			}
			clear(dr[t+1:])
		}
		// dQ += dS K ; dK += dS^T Q
		kern.GemmSerial(false, false, T, hs, T, dp, T, k, C3, dq, C3, true)
		kern.GemmSerial(true, false, T, hs, T, dp, T, q, C3, dk, C3, true)
	})
}

const geluK = 0.7978845608028654 // sqrt(2/pi)

func geluForward(out, inp []float32) {
	n := len(inp)
	parallelRows(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := float64(inp[i])
			u := geluK * (x + 0.044715*x*x*x)
			out[i] = float32(0.5 * x * (1 + math.Tanh(u)))
		}
	})
}

func geluBackward(dinp, inp, dout []float32) {
	n := len(inp)
	parallelRows(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := float64(inp[i])
			u := geluK * (x + 0.044715*x*x*x)
			th := math.Tanh(u)
			sech2 := 1 - th*th
			g := 0.5*(1+th) + 0.5*x*sech2*geluK*(1+3*0.044715*x*x)
			dinp[i] += float32(g) * dout[i]
		}
	})
}

func residualForward(out, a, b []float32) {
	parallelRows(len(out), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = a[i] + b[i]
		}
	})
}

// softmaxForward turns logits into probabilities in place, row by row.
func softmaxForward(logits []float32, N, V int) {
	parallelRows(N, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			softmaxRow(logits[r*V : r*V+V])
		}
	})
}

func softmaxRow(row []float32) {
	mx := row[0]
	for _, v := range row {
		mx = max(mx, v)
	}
	var sum float32
	for i, v := range row {
		e := float32(math.Exp(float64(v - mx)))
		row[i] = e
		sum += e
	}
	inv := 1 / sum
	for i := range row {
		row[i] *= inv
	}
}
