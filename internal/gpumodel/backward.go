//go:build cuda

package gpumodel

import (
	"fmt"
	"math"

	"tint/internal/gpu"
	"tint/internal/model"
)

// gradState holds gradients and backward scratch buffers (allocated on
// the first Backward call).
type gradState struct {
	arena            *gpu.Buf
	grads            *gpu.Buf // same layout as the parameters
	weights          *gpu.Buf // per-position loss weights [N]
	dres, dtmp, dqkv *gpu.Buf
	dfch, dfchGelu   *gpu.Buf
	datt             *gpu.Buf // [B,H,T,T]
	wHost            []float32
}

func (m *Model) ensureGrads() error {
	if m.g != nil {
		return nil
	}
	c := m.Cfg
	N, C, F, H := m.B*m.T, c.Dim, c.FFN, c.Heads
	P := m.params.Len()
	sizes := []int{P, N, N * C, N * C, 3 * N * C, N * F, N * F, m.B * H * m.T * m.T}
	total := 0
	for _, s := range sizes {
		total += s
	}
	arena, err := m.dev.Alloc(total)
	if err != nil {
		return err
	}
	g := &gradState{arena: arena, wHost: make([]float32, N)}
	off := 0
	take := func(n int) *gpu.Buf {
		b := arena.Slice(off, n)
		off += n
		return b
	}
	g.grads, g.weights = take(P), take(N)
	g.dres, g.dtmp, g.dqkv = take(N*C), take(N*C), take(3*N*C)
	g.dfch, g.dfchGelu, g.datt = take(N*F), take(N*F), take(m.B*H*m.T*m.T)
	if err := g.grads.Zero(); err != nil {
		arena.Free()
		return err
	}
	m.g = g
	return nil
}

// gw returns the gradient view of a parameter tensor.
func (m *Model) gw(t *model.Tensor) *gpu.Buf { return m.g.grads.Slice(t.Off, len(t.Data)) }

// ZeroGrad clears the gradients.
func (m *Model) ZeroGrad() error {
	if err := m.ensureGrads(); err != nil {
		return err
	}
	return m.g.grads.Zero()
}

// Grads downloads the accumulated gradients into dst (same config).
func (m *Model) Grads(dst *model.Params) error {
	if m.g == nil {
		clear(dst.All)
		return nil
	}
	return m.g.grads.Download(dst.All)
}

// matmulBackward: dinp = dout·w (overwritten), dw += doutᵀ·inp, db += Σ dout.
func (m *Model) matmulBackward(e *errs, dinp *gpu.Buf, w, b *model.Tensor, dout, inp *gpu.Buf, N, IC, OC int) {
	e.do(m.dev.Gemm(false, false, N, IC, OC, dout, OC, m.w(w), IC, dinp, IC, false))
	e.do(m.dev.Gemm(true, false, OC, IC, N, dout, OC, inp, IC, m.gw(w), IC, true))
	if b != nil {
		e.do(m.dev.BiasBackward(m.gw(b), dout, N, OC))
	}
}

// attentionBackward writes dqkv (overwritten) from dout = d(atty).
func (m *Model) attentionBackward(e *errs, dqkv, dout *gpu.Buf, la *layerActs) {
	B, T, C, H := m.B, m.cur, m.Cfg.Dim, m.Cfg.Heads
	hs, C3, TT := C/H, 3*C, T*T
	dp := m.g.datt
	for h := 0; h < H; h++ {
		// dP = dY·Vᵀ ; dV = Pᵀ·dY
		e.do(m.dev.GemmStridedBatched(false, true, T, T, hs,
			dout.At(h*hs), C, T*C, la.qkv.At(2*C+h*hs), C3, T*C3, dp.At(h*TT), T, H*TT, B, false))
		e.do(m.dev.GemmStridedBatched(true, false, T, hs, T,
			la.att.At(h*TT), T, H*TT, dout.At(h*hs), C, T*C, dqkv.At(2*C+h*hs), C3, T*C3, B, false))
	}
	e.do(m.dev.AttnSoftmaxBackward(dp, la.att, B*H*T, T, float32(1/math.Sqrt(float64(hs)))))
	for h := 0; h < H; h++ {
		// dQ = dS·K ; dK = dSᵀ·Q
		e.do(m.dev.GemmStridedBatched(false, false, T, hs, T,
			dp.At(h*TT), T, H*TT, la.qkv.At(C+h*hs), C3, T*C3, dqkv.At(h*hs), C3, T*C3, B, false))
		e.do(m.dev.GemmStridedBatched(true, false, T, hs, T,
			dp.At(h*TT), T, H*TT, la.qkv.At(h*hs), C3, T*C3, dqkv.At(C+h*hs), C3, T*C3, B, false))
	}
}

// Backward accumulates parameter gradients for the loss Σ w[r]·CE(r), as
// model.Model.Backward: weights nil means the mean over valid targets.
// Must follow Forward (or ForwardT) with the same targets; destroys the
// probabilities.
func (m *Model) Backward(targets []int32, weights []float32) error {
	c := m.Cfg
	B, T := m.B, m.cur
	N, C, F, V := B*T, c.Dim, c.FFN, c.Vocab
	if T == 0 {
		return fmt.Errorf("gpumodel: Backward without Forward")
	}
	if len(targets) != N || (weights != nil && len(weights) != N) {
		return fmt.Errorf("gpumodel: backward needs %d targets/weights", N)
	}
	if err := m.ensureGrads(); err != nil {
		return err
	}
	g, p := m.g, m.layout
	nValid := 0
	for _, y := range targets {
		if y >= 0 {
			nValid++
		}
	}
	for r, y := range targets {
		switch {
		case y < 0:
			g.wHost[r] = 0
		case weights != nil:
			g.wHost[r] = weights[r]
		default:
			g.wHost[r] = 1 / float32(nValid)
		}
	}
	var e errs
	e.do(g.weights.Upload(g.wHost))
	e.do(m.targets.UploadInt32(targets))
	e.do(m.dev.XentBackward(m.logits, m.targets, g.weights, N, V))
	dlogits := m.logits

	m.matmulBackward(&e, g.dtmp, p.WTE, nil, dlogits, m.lnf, N, C, V)
	e.do(g.dres.Zero())
	e.do(m.dev.LayerNormBackward(g.dres, m.gw(p.LNFW), m.gw(p.LNFB), g.dtmp, m.residual(c.Layers), m.w(p.LNFW), m.lnfMean, m.lnfRstd, N, C))

	for l := c.Layers - 1; l >= 0; l-- {
		lp, la := &p.Layers[l], &m.layers[l]
		res := m.residual(l)
		// MLP branch
		m.matmulBackward(&e, g.dfchGelu, lp.FCProjW, lp.FCProjB, g.dres, la.fchGelu, N, F, C)
		e.do(m.dev.GeluBackward(g.dfch, la.fch, g.dfchGelu, N*F))
		m.matmulBackward(&e, g.dtmp, lp.FCW, lp.FCB, g.dfch, la.ln2, N, C, F)
		e.do(m.dev.LayerNormBackward(g.dres, m.gw(lp.LN2W), m.gw(lp.LN2B), g.dtmp, la.res2, m.w(lp.LN2W), la.ln2Mean, la.ln2Rstd, N, C))
		// attention branch
		m.matmulBackward(&e, g.dtmp, lp.AttProjW, lp.AttProjB, g.dres, la.atty, N, C, C)
		m.attentionBackward(&e, g.dqkv, g.dtmp, la)
		m.matmulBackward(&e, g.dtmp, lp.QKVW, lp.QKVB, g.dqkv, la.ln1, N, C, 3*C)
		e.do(m.dev.LayerNormBackward(g.dres, m.gw(lp.LN1W), m.gw(lp.LN1B), g.dtmp, res, m.w(lp.LN1W), la.ln1Mean, la.ln1Rstd, N, C))
	}
	e.do(m.dev.EncoderBackward(m.gw(p.WTE), m.gw(p.WPE), g.dres, m.inputs, N, T, C))
	return e.err
}

// optState is the AdamW state on the GPU.
type optState struct {
	host    *model.AdamW // hyperparameters and step counter
	arena   *gpu.Buf
	m, v    *gpu.Buf
	decay   *gpu.Buf
	partial *gpu.Buf
	partH   []float32
}

// SetOptimizer uploads AdamW state (moments, step, hyperparameters) from
// o, which must belong to a parameter set of the same config.
func (m *Model) SetOptimizer(o *model.AdamW) error {
	P := m.params.Len()
	if len(o.M) != P || len(o.V) != P {
		return fmt.Errorf("gpumodel: optimizer has %d/%d moments, model %d parameters", len(o.M), len(o.V), P)
	}
	if m.opt == nil {
		arena, err := m.dev.Alloc(3*P + gpu.SumSqBlocks)
		if err != nil {
			return err
		}
		s := &optState{arena: arena, partH: make([]float32, gpu.SumSqBlocks)}
		s.m, s.v, s.decay = arena.Slice(0, P), arena.Slice(P, P), arena.Slice(2*P, P)
		s.partial = arena.Slice(3*P, gpu.SumSqBlocks)
		decay := make([]float32, P)
		for _, t := range m.layout.Tensors {
			if t.Decay {
				for i := range t.Data {
					decay[t.Off+i] = 1
				}
			}
		}
		if err := s.decay.Upload(decay); err != nil {
			arena.Free()
			return err
		}
		m.opt = s
	}
	m.opt.host = o
	if err := m.opt.m.Upload(o.M); err != nil {
		return err
	}
	return m.opt.v.Upload(o.V)
}

// GetOptimizer downloads the moments into o (the step counter and
// hyperparameters are shared with the object given to SetOptimizer).
func (m *Model) GetOptimizer(o *model.AdamW) error {
	if m.opt == nil {
		return fmt.Errorf("gpumodel: no optimizer")
	}
	o.Step = m.opt.host.Step
	if err := m.opt.m.Download(o.M); err != nil {
		return err
	}
	return m.opt.v.Download(o.V)
}

// GradNorm returns the global L2 norm of the gradients.
func (m *Model) GradNorm() (float32, error) {
	if err := m.ensureGrads(); err != nil {
		return 0, err
	}
	if m.opt == nil {
		return 0, fmt.Errorf("gpumodel: GradNorm needs SetOptimizer")
	}
	s := m.opt
	if err := m.dev.SumSq(s.partial, m.g.grads); err != nil {
		return 0, err
	}
	if err := s.partial.Download(s.partH); err != nil {
		return 0, err
	}
	var sum float64
	for _, v := range s.partH {
		sum += float64(v)
	}
	return float32(math.Sqrt(sum)), nil
}

// Update applies one AdamW step with learning rate lr and gradient
// clipping to global norm clip (if > 0), as model.AdamW.Update. Returns
// the gradient norm before clipping.
func (m *Model) Update(lr, clip float32) (float32, error) {
	norm, err := m.GradNorm()
	if err != nil {
		return 0, err
	}
	o := m.opt.host
	scale := float32(1)
	if clip > 0 && norm > clip {
		scale = clip / norm
	}
	o.Step++
	a := gpu.AdamWParams{
		LR: lr, Scale: scale, Beta1: o.Beta1, Beta2: o.Beta2,
		B1Corr:      1 - float32(math.Pow(float64(o.Beta1), float64(o.Step))),
		B2Corr:      1 - float32(math.Pow(float64(o.Beta2), float64(o.Step))),
		Eps:         o.Eps,
		WeightDecay: o.WeightDecay,
	}
	return norm, m.dev.AdamW(m.params, m.opt.m, m.opt.v, m.g.grads, m.opt.decay, a)
}
