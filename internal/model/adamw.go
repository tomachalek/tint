package model

import (
	"math"

	"tint/internal/kern"
)

// AdamW is the Adam optimizer with decoupled weight decay.
type AdamW struct {
	Beta1, Beta2, Eps, WeightDecay float32
	Step                           int
	M, V                           []float32

	decayMask []bool // per tensor
	params    *Params
}

// NewAdamW creates an optimizer for p with the usual GPT hyperparameters.
func NewAdamW(p *Params) *AdamW {
	o := &AdamW{Beta1: 0.9, Beta2: 0.95, Eps: 1e-8, WeightDecay: 0.1,
		M: make([]float32, len(p.All)), V: make([]float32, len(p.All)), params: p}
	return o
}

// Bind attaches the optimizer to a parameter set (needed after Load).
func (o *AdamW) Bind(p *Params) { o.params = p }

// GradNorm returns the global L2 norm of g.
func GradNorm(g *Params) float32 {
	var s float64
	for _, v := range g.All {
		s += float64(v) * float64(v)
	}
	return float32(math.Sqrt(s))
}

// Update applies one optimizer step with learning rate lr. Gradients are
// clipped to a global norm of clip (if clip > 0). Returns the grad norm.
func (o *AdamW) Update(g *Params, lr, clip float32) float32 {
	norm := GradNorm(g)
	scale := float32(1)
	if clip > 0 && norm > clip {
		scale = clip / norm
	}
	o.Step++
	b1c := 1 - float32(math.Pow(float64(o.Beta1), float64(o.Step)))
	b2c := 1 - float32(math.Pow(float64(o.Beta2), float64(o.Step)))
	p := o.params
	off := 0
	type job struct {
		lo, hi int
		decay  bool
	}
	var jobs []job
	for _, t := range p.Tensors {
		n := len(t.Data)
		for lo := 0; lo < n; lo += 1 << 16 {
			jobs = append(jobs, job{off + lo, off + min(lo+1<<16, n), t.Decay})
		}
		off += n
	}
	kern.ParallelFor(len(jobs), func(i int) {
		j := jobs[i]
		wd := float32(0)
		if j.decay {
			wd = o.WeightDecay
		}
		for k := j.lo; k < j.hi; k++ {
			gr := g.All[k] * scale
			m := o.Beta1*o.M[k] + (1-o.Beta1)*gr
			v := o.Beta2*o.V[k] + (1-o.Beta2)*gr*gr
			o.M[k], o.V[k] = m, v
			mh, vh := m/b1c, v/b2c
			p.All[k] -= lr * (mh/(float32(math.Sqrt(float64(vh)))+o.Eps) + wd*p.All[k])
		}
	})
	return norm
}

// CosineLR returns the learning rate at step with linear warmup and cosine
// decay to minFrac*maxLR at totalSteps.
func CosineLR(step, warmup, totalSteps int, maxLR, minFrac float32) float32 {
	if step < warmup {
		return maxLR * float32(step+1) / float32(warmup)
	}
	if step >= totalSteps {
		return maxLR * minFrac
	}
	r := float64(step-warmup) / float64(max(1, totalSteps-warmup))
	c := 0.5 * (1 + math.Cos(math.Pi*r))
	return maxLR * (minFrac + (1-minFrac)*float32(c))
}
