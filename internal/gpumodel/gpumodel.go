//go:build cuda

// Package gpumodel runs the tint transformer on an NVIDIA GPU. It mirrors
// model.Model (same parameter layout, same maths) but keeps parameters and
// activations in GPU memory: per step only the token ids go up and the
// per-position losses come back.
//
// Matrix products use cuBLAS; everything else uses the kernels in
// internal/gpu/kernels.cu. Steering vectors and head masks are not
// supported here — the GPU model is for training; inspection stays on the
// CPU model.
package gpumodel

import (
	"fmt"
	"math"

	"tint/internal/gpu"
	"tint/internal/model"
)

// Available reports whether GPU support was compiled in.
func Available() bool { return true }

// Model is a GPT whose parameters and activations live on the GPU. It is
// built for B sequences of up to T tokens; ForwardT runs shorter ones.
type Model struct {
	Cfg  model.Config
	B, T int // batch size and maximum sequence length
	cur  int // sequence length of the last forward pass

	dev    *gpu.Device
	layout *model.Params // host-side tensor layout (offsets into params)
	params *gpu.Buf

	arena           *gpu.Buf // all activations in one allocation
	inputs, targets *gpu.Buf // int32
	encoded         *gpu.Buf
	layers          []layerActs
	lnf, lnfMean    *gpu.Buf
	lnfRstd         *gpu.Buf
	logits, losses  *gpu.Buf // logits become probabilities after Forward

	lossHost []float32

	g   *gradState // allocated by the first Backward / ZeroGrad
	opt *optState  // allocated by SetOptimizer
}

type layerActs struct {
	ln1, ln1Mean, ln1Rstd *gpu.Buf
	qkv, atty, att        *gpu.Buf
	attProj, res2         *gpu.Buf
	ln2, ln2Mean, ln2Rstd *gpu.Buf
	fch, fchGelu          *gpu.Buf
	fcProj, res3          *gpu.Buf
}

// New allocates a model for batches of B×T tokens on dev. Parameters are
// uninitialised until SetParams.
func New(dev *gpu.Device, cfg model.Config, B, T int) (*Model, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if T <= 0 || T > cfg.Ctx || B <= 0 {
		return nil, fmt.Errorf("gpumodel: bad batch shape B=%d T=%d (ctx %d)", B, T, cfg.Ctx)
	}
	m := &Model{Cfg: cfg, B: B, T: T, dev: dev, layout: model.NewParams(cfg)}
	var err error
	if m.params, err = dev.Alloc(len(m.layout.All)); err != nil {
		return nil, err
	}
	N, C, F, V, H := B*T, cfg.Dim, cfg.FFN, cfg.Vocab, cfg.Heads
	perLayer := []int{N * C, N, N, 3 * N * C, N * C, B * H * T * T, N * C, N * C, N * C, N, N, N * F, N * F, N * C, N * C}
	total := 2*N + N*C + N*C + 2*N + N*V + N
	for _, s := range perLayer {
		total += s * cfg.Layers
	}
	if m.arena, err = dev.Alloc(total); err != nil {
		m.params.Free()
		return nil, err
	}
	off := 0
	take := func(n int) *gpu.Buf {
		b := m.arena.Slice(off, n)
		off += n
		return b
	}
	m.inputs, m.targets = take(N), take(N)
	m.encoded = take(N * C)
	m.layers = make([]layerActs, cfg.Layers)
	for l := range m.layers {
		la := &m.layers[l]
		la.ln1, la.ln1Mean, la.ln1Rstd = take(N*C), take(N), take(N)
		la.qkv, la.atty, la.att = take(3*N*C), take(N*C), take(B*H*T*T)
		la.attProj, la.res2 = take(N*C), take(N*C)
		la.ln2, la.ln2Mean, la.ln2Rstd = take(N*C), take(N), take(N)
		la.fch, la.fchGelu, la.fcProj, la.res3 = take(N*F), take(N*F), take(N*C), take(N*C)
	}
	m.lnf, m.lnfMean, m.lnfRstd = take(N*C), take(N), take(N)
	m.logits, m.losses = take(N*V), take(N)
	m.lossHost = make([]float32, N)
	return m, nil
}

// Free releases the GPU memory.
func (m *Model) Free() {
	m.params.Free()
	m.arena.Free()
	if m.g != nil {
		m.g.arena.Free()
	}
	if m.opt != nil {
		m.opt.arena.Free()
	}
}

// MemoryBytes returns the GPU memory held by the model.
func (m *Model) MemoryBytes() int64 {
	n := m.params.Len() + m.arena.Len()
	if m.g != nil {
		n += m.g.arena.Len()
	}
	if m.opt != nil {
		n += m.opt.arena.Len()
	}
	return int64(n) * 4
}

// SetParams uploads parameter values (same config).
func (m *Model) SetParams(p *model.Params) error {
	if len(p.All) != m.params.Len() {
		return fmt.Errorf("gpumodel: parameter count %d, model has %d", len(p.All), m.params.Len())
	}
	return m.params.Upload(p.All)
}

// GetParams downloads the parameters into p (same config).
func (m *Model) GetParams(p *model.Params) error {
	if len(p.All) != m.params.Len() {
		return fmt.Errorf("gpumodel: parameter count %d, model has %d", len(p.All), m.params.Len())
	}
	return m.params.Download(p.All)
}

// w returns the GPU view of a parameter tensor.
func (m *Model) w(t *model.Tensor) *gpu.Buf { return m.params.Slice(t.Off, len(t.Data)) }

func (m *Model) residual(l int) *gpu.Buf {
	if l == 0 {
		return m.encoded
	}
	return m.layers[l-1].res3
}

// errs keeps the first error of a sequence of GPU calls.
type errs struct{ err error }

func (e *errs) do(err error) {
	if e.err == nil && err != nil {
		e.err = err
	}
}

// matmul: out[N,OC] = inp[N,IC] @ w[OC,IC]^T + b.
func (m *Model) matmul(e *errs, out, inp *gpu.Buf, w, b *model.Tensor, N, IC, OC int) {
	e.do(m.dev.Gemm(false, true, N, OC, IC, inp, IC, m.w(w), IC, out, OC, false))
	if b != nil {
		e.do(m.dev.AddBias(out, m.w(b), N, OC))
	}
}

// attention: causal multi-head self-attention, as model.attentionForward.
func (m *Model) attention(e *errs, la *layerActs) {
	B, T, C, H := m.B, m.cur, m.Cfg.Dim, m.Cfg.Heads
	hs, C3 := C/H, 3*C
	// scores[b,h] = Q_bh · K_bhᵀ, batched over b for each head
	for h := 0; h < H; h++ {
		e.do(m.dev.GemmStridedBatched(false, true, T, T, hs,
			la.qkv.At(h*hs), C3, T*C3,
			la.qkv.At(C+h*hs), C3, T*C3,
			la.att.At(h*T*T), T, H*T*T, B, false))
	}
	e.do(m.dev.CausalSoftmax(la.att, B*H*T, T, float32(1/math.Sqrt(float64(hs)))))
	// y_bh = P_bh · V_bh, written into the head's columns of atty
	for h := 0; h < H; h++ {
		e.do(m.dev.GemmStridedBatched(false, false, T, hs, T,
			la.att.At(h*T*T), T, H*T*T,
			la.qkv.At(2*C+h*hs), C3, T*C3,
			la.atty.At(h*hs), C, T*C, B, false))
	}
}

// Forward runs the network on inputs ([B*T] token ids) and returns the
// mean cross-entropy against targets (ids < 0 are ignored). If targets is
// nil the loss is not computed (0 is returned) but probabilities still are.
func (m *Model) Forward(inputs, targets []int32) (float32, error) {
	return m.ForwardT(inputs, targets, m.T)
}

// ForwardT is Forward for sequences of length T <= m.T ([B*T] tokens).
func (m *Model) ForwardT(inputs, targets []int32, T int) (float32, error) {
	c := m.Cfg
	if T <= 0 || T > m.T {
		return 0, fmt.Errorf("gpumodel: sequence length %d outside 1..%d", T, m.T)
	}
	m.cur = T
	B := m.B
	N, C, F, V := B*T, c.Dim, c.FFN, c.Vocab
	if len(inputs) != N || (targets != nil && len(targets) != N) {
		return 0, fmt.Errorf("gpumodel: forward needs %d tokens, got %d inputs / %d targets", N, len(inputs), len(targets))
	}
	for _, id := range inputs {
		if id < 0 || int(id) >= V {
			return 0, fmt.Errorf("gpumodel: token id %d out of range", id)
		}
	}
	for _, id := range targets {
		if int(id) >= V {
			return 0, fmt.Errorf("gpumodel: target id %d out of range", id)
		}
	}
	p := m.layout
	var e errs
	e.do(m.inputs.UploadInt32(inputs))
	if targets != nil {
		e.do(m.targets.UploadInt32(targets))
	} else {
		ign := make([]int32, N)
		for i := range ign {
			ign[i] = -1
		}
		e.do(m.targets.UploadInt32(ign))
	}
	e.do(m.dev.EncoderForward(m.encoded, m.inputs, m.w(p.WTE), m.w(p.WPE), N, T, C))
	for l := 0; l < c.Layers; l++ {
		lp, la := &p.Layers[l], &m.layers[l]
		res := m.residual(l)
		e.do(m.dev.LayerNormForward(la.ln1, la.ln1Mean, la.ln1Rstd, res, m.w(lp.LN1W), m.w(lp.LN1B), N, C))
		m.matmul(&e, la.qkv, la.ln1, lp.QKVW, lp.QKVB, N, C, 3*C)
		m.attention(&e, la)
		m.matmul(&e, la.attProj, la.atty, lp.AttProjW, lp.AttProjB, N, C, C)
		e.do(m.dev.ResidualForward(la.res2, res, la.attProj, N*C))
		e.do(m.dev.LayerNormForward(la.ln2, la.ln2Mean, la.ln2Rstd, la.res2, m.w(lp.LN2W), m.w(lp.LN2B), N, C))
		m.matmul(&e, la.fch, la.ln2, lp.FCW, lp.FCB, N, C, F)
		e.do(m.dev.GeluForward(la.fchGelu, la.fch, N*F))
		m.matmul(&e, la.fcProj, la.fchGelu, lp.FCProjW, lp.FCProjB, N, F, C)
		e.do(m.dev.ResidualForward(la.res3, la.res2, la.fcProj, N*C))
	}
	e.do(m.dev.LayerNormForward(m.lnf, m.lnfMean, m.lnfRstd, m.residual(c.Layers), m.w(p.LNFW), m.w(p.LNFB), N, C))
	m.matmul(&e, m.logits, m.lnf, p.WTE, nil, N, C, V)
	e.do(m.dev.SoftmaxXent(m.logits, m.losses, m.targets, N, V))
	if targets == nil {
		e.do(m.dev.Sync())
		return 0, e.err
	}
	e.do(m.losses.Download(m.lossHost)) // waits for the GPU
	if e.err != nil {
		return 0, e.err
	}
	var sum float64
	n := 0
	for r, y := range targets {
		if y >= 0 {
			sum += float64(m.lossHost[r])
			n++
		}
	}
	if n == 0 {
		return 0, nil
	}
	return float32(sum / float64(n)), nil
}

// Probs downloads the next-token probabilities of the last Forward
// ([B*T, V] for the T of that call).
func (m *Model) Probs(dst []float32) error { return m.logits.Download(dst) }

// LastProbs downloads, for each of the B sequences, the next-token
// distribution after its last position: dst is [B, V].
func (m *Model) LastProbs(dst []float32) error {
	V, T := m.Cfg.Vocab, m.cur
	if len(dst) != m.B*V {
		return fmt.Errorf("gpumodel: LastProbs needs %d floats", m.B*V)
	}
	for b := 0; b < m.B; b++ {
		row := (b*T + T - 1) * V
		if err := m.logits.Slice(row, V).Download(dst[b*V : (b+1)*V]); err != nil {
			return err
		}
	}
	return nil
}
