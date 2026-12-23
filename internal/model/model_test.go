package model

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func tinyCfg() Config { return Config{Vocab: 13, Dim: 8, Layers: 2, Heads: 2, Ctx: 6, FFN: 16} }

func randTokens(r *rand.Rand, n, V int) []int32 {
	s := make([]int32, n)
	for i := range s {
		s[i] = int32(r.IntN(V))
	}
	return s
}

func lossAt(m *Model, x, y []int32, w []float32, B, T int) float64 {
	m.Forward(x, B, T)
	m.Loss(y)
	if w == nil {
		return float64(m.Loss(y))
	}
	var s float64
	for r := range y {
		if y[r] >= 0 {
			s += float64(w[r]) * float64(m.Acts.Losses[r])
		}
	}
	return s
}

func gradCheck(t *testing.T, w []float32, mask [][]bool) {
	cfg := tinyCfg()
	r := rand.New(rand.NewPCG(7, 8))
	m, _ := New(cfg, 1)
	// make LN params and biases non-trivial so their gradients are tested
	for i := range m.P.All {
		m.P.All[i] += float32(r.NormFloat64() * 0.1)
	}
	m.HeadMask = mask
	B, T := 2, 5
	x := randTokens(r, B*T, cfg.Vocab)
	y := randTokens(r, B*T, cfg.Vocab)
	y[3] = -1 // ignored position
	if w != nil {
		w[3] = 0
	}
	m.Forward(x, B, T)
	m.Loss(y)
	m.ZeroGrad()
	m.Backward(y, w)

	const eps = 1e-2
	checked, bad := 0, 0
	for _, tn := range m.P.Tensors {
		gt := m.G.Tensor(tn.Name)
		for i := range tn.Data {
			if i%3 != 0 && len(tn.Data) > 30 { // sample big tensors
				continue
			}
			orig := tn.Data[i]
			tn.Data[i] = orig + eps
			lp := lossAt(m, x, y, w, B, T)
			tn.Data[i] = orig - eps
			lm := lossAt(m, x, y, w, B, T)
			tn.Data[i] = orig
			num := (lp - lm) / (2 * eps)
			ana := float64(gt.Data[i])
			err := math.Abs(num-ana) / math.Max(1e-2, math.Abs(num)+math.Abs(ana))
			checked++
			if err > 5e-2 && math.Abs(num-ana) > 2e-4 {
				bad++
				if bad < 10 {
					t.Errorf("%s[%d]: numeric %.6g analytic %.6g", tn.Name, i, num, ana)
				}
			}
		}
	}
	if bad > 0 {
		t.Fatalf("%d/%d gradient mismatches", bad, checked)
	}
	t.Logf("checked %d gradients", checked)
}

func TestGradMean(t *testing.T) { gradCheck(t, nil, nil) }

func TestGradWeighted(t *testing.T) {
	w := make([]float32, 10)
	for i := range w {
		w[i] = float32(i%4) - 1.3
	}
	gradCheck(t, w, nil)
}

func TestGradHeadMask(t *testing.T) { gradCheck(t, nil, [][]bool{{false, true}, {true, false}}) }

func TestInitialLoss(t *testing.T) {
	cfg := Config{Vocab: 512, Dim: 32, Layers: 2, Heads: 4, Ctx: 16, FFN: 64}
	m, _ := New(cfg, 3)
	r := rand.New(rand.NewPCG(1, 1))
	x := randTokens(r, 4*16, cfg.Vocab)
	y := randTokens(r, 4*16, cfg.Vocab)
	m.Forward(x, 4, 16)
	l := m.Loss(y)
	if want := math.Log(512); math.Abs(float64(l)-want) > 0.2 {
		t.Fatalf("initial loss %.3f, want ~%.3f", l, want)
	}
	if n := cfg.NumParams(); n != len(m.P.All) {
		t.Fatalf("NumParams %d != %d", n, len(m.P.All))
	}
}

// The model must be able to memorise a short sequence.
func TestOverfit(t *testing.T) {
	cfg := Config{Vocab: 32, Dim: 32, Layers: 2, Heads: 2, Ctx: 16, FFN: 64}
	m, _ := New(cfg, 5)
	opt := NewAdamW(m.P)
	opt.WeightDecay = 0
	seq := []int32{1, 5, 9, 2, 7, 7, 3, 11, 4, 20, 8, 6, 13, 2, 9, 30, 17}
	x, y := seq[:16], seq[1:17]
	var l float32
	for step := 0; step < 300; step++ {
		m.Forward(x, 1, 16)
		l = m.Loss(y)
		m.ZeroGrad()
		m.Backward(y, nil)
		opt.Update(m.G, 3e-3, 1)
	}
	if l > 0.05 {
		t.Fatalf("did not overfit: loss %.4f", l)
	}
	// greedy generation reproduces the sequence
	out := m.Generate(seq[:1], 15, SampleOpts{}, nil, -1, nil)
	for i := range out {
		if out[i] != seq[i] {
			t.Fatalf("generated %v, want %v", out, seq[:16])
		}
	}
}

func TestCheckpointRoundtrip(t *testing.T) {
	cfg := tinyCfg()
	m, _ := New(cfg, 9)
	opt := NewAdamW(m.P)
	opt.Step = 42
	opt.M[3] = 1.5
	path := filepath.Join(t.TempDir(), "m.ckpt")
	if err := Save(path, Checkpoint{Config: cfg, Step: 7, TokHash: "abc"}, m.P, opt); err != nil {
		t.Fatal(err)
	}
	ck, p, o2, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if ck.Step != 7 || ck.TokHash != "abc" || o2 == nil || o2.Step != 42 || o2.M[3] != 1.5 {
		t.Fatalf("bad roundtrip: %+v", ck)
	}
	for i := range p.All {
		if p.All[i] != m.P.All[i] {
			t.Fatal("params differ")
		}
	}
	os.Remove(path)
}

func TestNoRepeatNgram(t *testing.T) {
	// a distribution that strongly prefers token 1, then 2
	probs := []float32{0.01, 0.9, 0.08, 0.01}
	o := SampleOpts{Temperature: 0, NoRepeatNgram: 3}
	// history "1 1 1": the 3-gram (1,1,1) exists, so 1 is banned after "1 1"
	if id, _ := Sample(probs, []int32{1, 1, 1}, o, nil); id != 2 {
		t.Errorf("greedy with ban: got %d, want 2", id)
	}
	// "2 1 1" does not contain (1,1,1) yet: 1 is allowed
	if id, _ := Sample(probs, []int32{2, 1, 1}, o, nil); id != 1 {
		t.Errorf("no repeat yet: got %d, want 1", id)
	}
	// N=1 would ban every token seen so far; the ban is dropped if it covers everything
	if id, _ := Sample(probs, []int32{0, 1, 2, 3}, SampleOpts{NoRepeatNgram: 1}, nil); id != 1 {
		t.Errorf("all banned: got %d, want 1", id)
	}
	// sampling paths never pick a banned token
	rng := rand.New(rand.NewPCG(1, 2))
	for _, so := range []SampleOpts{{Temperature: 1, NoRepeatNgram: 3}, {Temperature: 1, TopK: 3, NoRepeatNgram: 3}} {
		for i := 0; i < 200; i++ {
			if id, _ := Sample(probs, []int32{1, 1, 1}, so, rng); id == 1 {
				t.Fatalf("%+v sampled a banned token", so)
			}
		}
	}
}
