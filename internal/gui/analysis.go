package gui

import (
	"math"
	"math/rand/v2"
	"strings"
	"sync/atomic"

	"tint/internal/bpe"
	"tint/internal/kern"
	"tint/internal/model"
)

// Analysis is an immutable snapshot of everything the GUI shows about one
// forward pass over the current text.
type Analysis struct {
	Tokens []int32
	Strs   []string // display strings of tokens
	L, H   int
	T, F   int
	C      int // model dimension
	// Att[l][h] is the T x T attention matrix (row = query position).
	Att [][][]float32
	// QKV[l] is the T x 3C matrix of query, key and value vectors (q | k | v,
	// each split evenly between the heads).
	QKV [][]float32
	// ResidNorm[l][t]: L2 norm of the residual stream entering layer l
	// (l == L: after the last block).
	ResidNorm [][]float32
	// AttNorm / MLPNorm [l][t]: size of each block's write to the residual.
	AttNorm, MLPNorm [][]float32
	// MLP[l] is the T x F matrix of MLP neuron activations.
	MLP [][]float32
	// Top[t] are the most likely next tokens after position t.
	Top [][]model.Candidate
	// Surprisal[t] = -log2 p(token[t] | tokens[<t]); 0 for t == 0.
	Surprisal []float32
	// Lens[l][t] is the logit lens: top tokens predicted from the residual
	// stream entering layer l (l == L is the real output).
	Lens [][][]model.Candidate
	// MeanSurprisal over positions 1..T-1 (bits per token).
	MeanSurprisal float32
}

// request kinds handled by the worker
type workReq struct {
	analyze  []int32 // tokens to analyse
	generate *genReq
	setModel *model.Model
	steer    []model.SteerVec
	headMask [][]bool
	setSteer bool
}

type genReq struct {
	prompt []int32
	n      int
	opts   model.SampleOpts
	seed   uint64
	stop   *atomic.Bool
}

type workResult struct {
	analysis *Analysis
	genToken bool // a token was produced during generation
	genDone  bool
	tokens   []int32
}

// worker owns the inference model; all model access goes through it.
type worker struct {
	tok  *bpe.Tokenizer
	m    *model.Model
	reqs chan workReq
	out  chan workResult
	wake func()
}

func newWorker(tok *bpe.Tokenizer, m *model.Model, wake func()) *worker {
	w := &worker{tok: tok, m: m, reqs: make(chan workReq, 16), out: make(chan workResult, 256), wake: wake}
	go w.loop()
	return w
}

func (w *worker) send(r workResult) {
	w.out <- r
	w.wake()
}

func (w *worker) loop() {
	for req := range w.reqs {
		switch {
		case req.setModel != nil:
			steer, mask := w.m.Steer, w.m.HeadMask
			w.m = req.setModel
			w.m.Steer, w.m.HeadMask = steer, mask
		case req.setSteer:
			w.m.Steer = req.steer
			w.m.HeadMask = req.headMask
		case req.analyze != nil:
			// coalesce queued analysis requests: only the newest matters
			toks := req.analyze
		drain:
			for {
				select {
				case r2, ok := <-w.reqs:
					if !ok { // the model was replaced
						return
					}
					if r2.analyze != nil {
						toks = r2.analyze
						continue
					}
					w.handleOther(r2)
				default:
					break drain
				}
			}
			w.send(workResult{analysis: analyze(w.m, w.tok, toks)})
		case req.generate != nil:
			w.generate(req.generate)
		}
	}
}

func (w *worker) handleOther(r workReq) {
	switch {
	case r.setModel != nil:
		steer, mask := w.m.Steer, w.m.HeadMask
		w.m = r.setModel
		w.m.Steer, w.m.HeadMask = steer, mask
	case r.setSteer:
		w.m.Steer, w.m.HeadMask = r.steer, r.headMask
	case r.generate != nil:
		w.generate(r.generate)
	}
}

func (w *worker) generate(g *genReq) {
	rng := rand.New(rand.NewPCG(g.seed, 11))
	toks := append([]int32(nil), g.prompt...)
	doc := w.tok.Special(bpe.DocToken)
	for i := 0; i < g.n && !g.stop.Load(); i++ {
		probs := w.m.Step(toks)
		id, _ := model.Sample(probs, toks, g.opts, rng)
		if id == doc {
			break
		}
		toks = append(toks, id)
		// window the analysed context to the model's context length
		w.send(workResult{genToken: true, tokens: append([]int32(nil), toks...)})
	}
	w.send(workResult{genDone: true, tokens: append([]int32(nil), toks...),
		analysis: analyze(w.m, w.tok, toks)})
}

// TokenDisplay renders a token so whitespace is visible.
func TokenDisplay(tok *bpe.Tokenizer, id int32) string {
	if tok.IsSpecial(id) {
		return "■" + strings.Trim(tok.TokenString(id), "<|>")
	}
	s := tok.TokenString(id)
	s = strings.ReplaceAll(s, "\n", "¶")
	s = strings.ReplaceAll(s, " ", "·")
	return s
}

func analyze(m *model.Model, tok *bpe.Tokenizer, toks []int32) *Analysis {
	c := m.Cfg
	if len(toks) > c.Ctx {
		toks = toks[len(toks)-c.Ctx:]
	}
	if len(toks) == 0 {
		return &Analysis{L: c.Layers, H: c.Heads, F: c.FFN, C: c.Dim}
	}
	T, C, V, L, H, F := len(toks), c.Dim, c.Vocab, c.Layers, c.Heads, c.FFN
	m.Forward(toks, 1, T)
	a := m.Acts
	an := &Analysis{Tokens: append([]int32(nil), toks...), L: L, H: H, T: T, F: F, C: C}
	for _, id := range toks {
		an.Strs = append(an.Strs, TokenDisplay(tok, id))
	}
	norms := func(x []float32) []float32 {
		out := make([]float32, T)
		for t := 0; t < T; t++ {
			var s float64
			for _, v := range x[t*C : t*C+C] {
				s += float64(v) * float64(v)
			}
			out[t] = float32(math.Sqrt(s))
		}
		return out
	}
	for l := 0; l <= L; l++ {
		an.ResidNorm = append(an.ResidNorm, norms(a.Residual(l)))
	}
	for l := 0; l < L; l++ {
		la := &a.Layers[l]
		heads := make([][]float32, H)
		for h := 0; h < H; h++ {
			heads[h] = append([]float32(nil), la.Att[h*T*T:(h+1)*T*T]...)
		}
		an.Att = append(an.Att, heads)
		an.QKV = append(an.QKV, append([]float32(nil), la.QKV[:3*T*C]...))
		an.MLP = append(an.MLP, append([]float32(nil), la.FCHGelu[:T*F]...))
		an.AttNorm = append(an.AttNorm, norms(la.AttProj))
		an.MLPNorm = append(an.MLPNorm, norms(la.FCProj))
	}
	an.Top = make([][]model.Candidate, T)
	an.Surprisal = make([]float32, T)
	var ssum float64
	for t := 0; t < T; t++ {
		row := a.Probs[t*V : t*V+V]
		an.Top[t] = model.TopK(row, 12)
		if t+1 < T {
			p := math.Max(float64(row[toks[t+1]]), 1e-30)
			an.Surprisal[t+1] = float32(-math.Log2(p))
			ssum += float64(an.Surprisal[t+1])
		}
	}
	if T > 1 {
		an.MeanSurprisal = float32(ssum / float64(T-1))
	}
	an.Lens = logitLens(m, T)
	return an
}

// logitLens decodes the residual stream entering every layer with the
// final layer norm and the (tied) unembedding.
func logitLens(m *model.Model, T int) [][][]model.Candidate {
	c := m.Cfg
	C, V, L := c.Dim, c.Vocab, c.Layers
	a := m.Acts
	p := m.P
	out := make([][][]model.Candidate, L+1)
	ln := make([]float32, T*C)
	logits := make([]float32, T*V)
	for l := 0; l <= L; l++ {
		res := a.Residual(l)
		for t := 0; t < T; t++ {
			x := res[t*C : t*C+C]
			var mean, v2 float64
			for _, v := range x {
				mean += float64(v)
			}
			mean /= float64(C)
			for _, v := range x {
				v2 += (float64(v) - mean) * (float64(v) - mean)
			}
			rstd := 1 / math.Sqrt(v2/float64(C)+1e-5)
			for i, v := range x {
				ln[t*C+i] = float32((float64(v)-mean)*rstd)*p.LNFW.Data[i] + p.LNFB.Data[i]
			}
		}
		kern.Gemm(false, true, T, V, C, ln, C, p.WTE.Data, C, logits, V, false)
		out[l] = make([][]model.Candidate, T)
		for t := 0; t < T; t++ {
			row := logits[t*V : t*V+V]
			softmaxInPlace(row)
			out[l][t] = model.TopK(row, 5)
		}
	}
	return out
}

func softmaxInPlace(row []float32) {
	mx := row[0]
	for _, v := range row {
		mx = max(mx, v)
	}
	var s float32
	for i, v := range row {
		e := float32(math.Exp(float64(v - mx)))
		row[i] = e
		s += e
	}
	for i := range row {
		row[i] /= s
	}
}
