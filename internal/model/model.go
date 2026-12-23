package model

import (
	"fmt"
	"math"
)

// Acts holds all activations of the last forward pass (B sequences of
// length T). They are exposed for visualisation.
type Acts struct {
	B, T    int
	Inputs  []int32
	Encoded []float32 // [N,C] token + position embedding = residual stream before layer 0
	Layers  []LayerActs
	LNF     []float32 // [N,C]
	LNFMean []float32
	LNFRstd []float32
	Probs   []float32 // [N,V] next token distribution (overwritten by Backward)
	Losses  []float32 // [N]
}

// LayerActs are the activations of one block.
type LayerActs struct {
	LN1, LN1Mean, LN1Rstd []float32
	QKV                   []float32 // [N,3C]
	Atty                  []float32 // [N,C] attention output before projection
	Att                   []float32 // [B,H,T,T] attention probabilities
	AttProj               []float32 // [N,C] attention contribution to the residual
	Res2                  []float32 // [N,C] residual after attention
	LN2, LN2Mean, LN2Rstd []float32
	FCH                   []float32 // [N,F] MLP pre-activation
	FCHGelu               []float32 // [N,F] MLP neuron activations
	FCProj                []float32 // [N,C] MLP contribution to the residual
	Res3                  []float32 // [N,C] residual after the block
}

// Residual returns the residual stream entering layer l (l == L gives the
// output of the last block).
func (a *Acts) Residual(l int) []float32 {
	if l == 0 {
		return a.Encoded
	}
	return a.Layers[l-1].Res3
}

// SteerVec adds Alpha*Vec to the residual stream after block Layer at all
// positions (activation steering).
type SteerVec struct {
	Layer int
	Vec   []float32
	Alpha float32
}

// Model is a GPT with its parameters, gradients and activation buffers.
type Model struct {
	Cfg Config
	P   *Params
	G   *Params // gradients (allocated by Backward)

	Acts  *Acts
	grads *gradBufs

	// Steer vectors applied during Forward (inference only).
	Steer []SteerVec
	// HeadMask[l][h] == true disables head h of layer l (ablation).
	HeadMask [][]bool
}

type gradBufs struct {
	n                int
	dres, dtmp, dqkv []float32
	dfch, dfchGelu   []float32
}

// New creates a model with freshly initialised parameters.
func New(cfg Config, seed uint64) (*Model, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	p := NewParams(cfg)
	p.Init(cfg, seed)
	return &Model{Cfg: cfg, P: p}, nil
}

// FromParams wraps existing parameters (not copied).
func FromParams(cfg Config, p *Params) *Model { return &Model{Cfg: cfg, P: p} }

// Clone returns a model with a copy of the parameters and no buffers.
func (m *Model) Clone() *Model {
	p := NewParams(m.Cfg)
	p.CopyFrom(m.P)
	return &Model{Cfg: m.Cfg, P: p}
}

func (m *Model) ensureActs(B, T int) *Acts {
	if a := m.Acts; a != nil && a.B == B && a.T == T {
		return a
	}
	c := m.Cfg
	N, C, F, V, H := B*T, c.Dim, c.FFN, c.Vocab, c.Heads
	// one allocation for everything
	sizes := []int{N * C, N * C, N, N, N * V, N}
	per := []int{N * C, N, N, 3 * N * C, N * C, B * H * T * T, N * C, N * C, N * C, N, N, N * F, N * F, N * C, N * C}
	total := 0
	for _, s := range sizes {
		total += s
	}
	for _, s := range per {
		total += s * c.Layers
	}
	buf := make([]float32, total)
	take := func(n int) []float32 {
		s := buf[:n:n]
		buf = buf[n:]
		return s
	}
	a := &Acts{B: B, T: T, Inputs: make([]int32, N)}
	a.Encoded = take(N * C)
	a.Layers = make([]LayerActs, c.Layers)
	for l := range a.Layers {
		la := &a.Layers[l]
		la.LN1, la.LN1Mean, la.LN1Rstd = take(N*C), take(N), take(N)
		la.QKV, la.Atty, la.Att = take(3*N*C), take(N*C), take(B*H*T*T)
		la.AttProj, la.Res2 = take(N*C), take(N*C)
		la.LN2, la.LN2Mean, la.LN2Rstd = take(N*C), take(N), take(N)
		la.FCH, la.FCHGelu, la.FCProj, la.Res3 = take(N*F), take(N*F), take(N*C), take(N*C)
	}
	a.LNF, a.LNFMean, a.LNFRstd = take(N*C), take(N), take(N)
	a.Probs, a.Losses = take(N*V), take(N)
	m.Acts = a
	return a
}

// Forward runs the network on inputs ([B*T] token ids) and leaves the
// next-token probabilities in Acts.Probs.
func (m *Model) Forward(inputs []int32, B, T int) {
	c := m.Cfg
	if T > c.Ctx || T <= 0 || len(inputs) != B*T {
		panic(fmt.Sprintf("model: bad forward shape B=%d T=%d len=%d ctx=%d", B, T, len(inputs), c.Ctx))
	}
	a := m.ensureActs(B, T)
	copy(a.Inputs, inputs)
	N, C, F, V, H := B*T, c.Dim, c.FFN, c.Vocab, c.Heads
	p := m.P
	for _, id := range inputs {
		if id < 0 || int(id) >= V {
			panic(fmt.Sprintf("model: token id %d out of range", id))
		}
	}
	encoderForward(a.Encoded, inputs, p.WTE.Data, p.WPE.Data, B, T, C)
	for l := 0; l < c.Layers; l++ {
		lp, la := &p.Layers[l], &a.Layers[l]
		res := a.Residual(l)
		var mask []bool
		if l < len(m.HeadMask) {
			mask = m.HeadMask[l]
		}
		layernormForward(la.LN1, la.LN1Mean, la.LN1Rstd, res, lp.LN1W.Data, lp.LN1B.Data, N, C)
		matmulForward(la.QKV, la.LN1, lp.QKVW.Data, lp.QKVB.Data, N, C, 3*C)
		attentionForward(la.Atty, la.Att, la.QKV, B, T, C, H, mask)
		matmulForward(la.AttProj, la.Atty, lp.AttProjW.Data, lp.AttProjB.Data, N, C, C)
		residualForward(la.Res2, res, la.AttProj)
		layernormForward(la.LN2, la.LN2Mean, la.LN2Rstd, la.Res2, lp.LN2W.Data, lp.LN2B.Data, N, C)
		matmulForward(la.FCH, la.LN2, lp.FCW.Data, lp.FCB.Data, N, C, F)
		geluForward(la.FCHGelu, la.FCH)
		matmulForward(la.FCProj, la.FCHGelu, lp.FCProjW.Data, lp.FCProjB.Data, N, F, C)
		residualForward(la.Res3, la.Res2, la.FCProj)
		for _, s := range m.Steer {
			if s.Layer == l && s.Alpha != 0 && len(s.Vec) == C {
				for r := 0; r < N; r++ {
					row := la.Res3[r*C : r*C+C]
					for i, v := range s.Vec {
						row[i] += s.Alpha * v
					}
				}
			}
		}
	}
	layernormForward(a.LNF, a.LNFMean, a.LNFRstd, a.Residual(c.Layers), p.LNFW.Data, p.LNFB.Data, N, C)
	matmulForward(a.Probs, a.LNF, p.WTE.Data, nil, N, C, V)
	softmaxForward(a.Probs, N, V)
}

// Loss computes the per-position cross entropy against targets (ids < 0
// are ignored) and returns the mean.
func (m *Model) Loss(targets []int32) float32 {
	a := m.Acts
	V := m.Cfg.Vocab
	var sum float64
	n := 0
	for r, y := range targets {
		if y < 0 {
			a.Losses[r] = 0
			continue
		}
		pr := a.Probs[r*V+int(y)]
		l := -math.Log(math.Max(float64(pr), 1e-30))
		a.Losses[r] = float32(l)
		sum += l
		n++
	}
	if n == 0 {
		return 0
	}
	return float32(sum / float64(n))
}

// Backward accumulates parameter gradients into m.G for the loss
// sum_r w[r] * CE(r). If weights is nil, w[r] = 1/(number of valid
// targets), i.e. the mean loss. Must follow Forward; destroys Acts.Probs.
func (m *Model) Backward(targets []int32, weights []float32) {
	c := m.Cfg
	a := m.Acts
	B, T := a.B, a.T
	N, C, F, V, H := B*T, c.Dim, c.FFN, c.Vocab, c.Heads
	if m.G == nil {
		m.G = NewParams(c)
	}
	if m.grads == nil || m.grads.n != N {
		m.grads = &gradBufs{n: N,
			dres: make([]float32, N*C), dtmp: make([]float32, N*C), dqkv: make([]float32, 3*N*C),
			dfch: make([]float32, N*F), dfchGelu: make([]float32, N*F)}
	}
	g, p, gb := m.G, m.P, m.grads

	// dlogits = w * (probs - onehot), in place
	nValid := 0
	for _, y := range targets {
		if y >= 0 {
			nValid++
		}
	}
	parallelRows(N, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := a.Probs[r*V : r*V+V]
			y := targets[r]
			var w float32
			if y >= 0 {
				if weights != nil {
					w = weights[r]
				} else {
					w = 1 / float32(nValid)
				}
			}
			if w == 0 {
				clear(row)
				continue
			}
			for i := range row {
				row[i] *= w
			}
			row[y] -= w
		}
	})

	clear(gb.dtmp)
	matmulBackward(gb.dtmp, g.WTE.Data, nil, a.Probs, a.LNF, p.WTE.Data, N, C, V)
	clear(gb.dres)
	layernormBackward(gb.dres, g.LNFW.Data, g.LNFB.Data, gb.dtmp, a.Residual(c.Layers), p.LNFW.Data, a.LNFMean, a.LNFRstd, N, C)

	for l := c.Layers - 1; l >= 0; l-- {
		lp, lg, la := &p.Layers[l], &g.Layers[l], &a.Layers[l]
		res := a.Residual(l)
		var mask []bool
		if l < len(m.HeadMask) {
			mask = m.HeadMask[l]
		}
		// MLP branch: res3 = res2 + proj(gelu(fc(ln2(res2))))
		clear(gb.dfchGelu)
		matmulBackward(gb.dfchGelu, lg.FCProjW.Data, lg.FCProjB.Data, gb.dres, la.FCHGelu, lp.FCProjW.Data, N, F, C)
		clear(gb.dfch)
		geluBackward(gb.dfch, la.FCH, gb.dfchGelu)
		clear(gb.dtmp)
		matmulBackward(gb.dtmp, lg.FCW.Data, lg.FCB.Data, gb.dfch, la.LN2, lp.FCW.Data, N, C, F)
		layernormBackward(gb.dres, lg.LN2W.Data, lg.LN2B.Data, gb.dtmp, la.Res2, lp.LN2W.Data, la.LN2Mean, la.LN2Rstd, N, C)
		// attention branch: res2 = res + proj(attn(qkv(ln1(res))))
		clear(gb.dtmp)
		matmulBackward(gb.dtmp, lg.AttProjW.Data, lg.AttProjB.Data, gb.dres, la.Atty, lp.AttProjW.Data, N, C, C)
		clear(gb.dqkv)
		attentionBackward(gb.dqkv, gb.dtmp, la.QKV, la.Att, B, T, C, H, mask)
		clear(gb.dtmp)
		matmulBackward(gb.dtmp, lg.QKVW.Data, lg.QKVB.Data, gb.dqkv, la.LN1, lp.QKVW.Data, N, C, 3*C)
		layernormBackward(gb.dres, lg.LN1W.Data, lg.LN1B.Data, gb.dtmp, res, lp.LN1W.Data, la.LN1Mean, la.LN1Rstd, N, C)
	}
	encoderBackward(g.WTE.Data, g.WPE.Data, gb.dres, a.Inputs, B, T, C)
}

// ZeroGrad clears the gradients.
func (m *Model) ZeroGrad() {
	if m.G != nil {
		clear(m.G.All)
	}
}
