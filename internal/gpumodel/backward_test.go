//go:build cuda

package gpumodel

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"tint/internal/model"
)

// testModel returns a CPU model with awkward sizes and non-trivial
// layer-norm parameters and biases.
func testModel(t *testing.T) (*model.Model, int, int) {
	cfg := model.Config{Vocab: 301, Dim: 48, Layers: 2, Heads: 3, Ctx: 40, FFN: 100}
	cpu, err := model.New(cfg, 11)
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(8, 9))
	for _, tn := range cpu.P.Tensors {
		if !tn.Decay {
			for i := range tn.Data {
				tn.Data[i] += float32(r.NormFloat64() * 0.1)
			}
		}
	}
	return cpu, 3, 37
}

// compareParams checks every tensor of got against want, relative to the
// tensor's largest value.
func compareParams(t *testing.T, what string, got, want *model.Params, tol float64) {
	t.Helper()
	worst, worstName := 0.0, ""
	for i, tw := range want.Tensors {
		d := maxRelDiff(got.Tensors[i].Data, tw.Data)
		if d > worst {
			worst, worstName = d, tw.Name
		}
		if d > tol {
			t.Errorf("%s: tensor %s differs from CPU: max rel diff %.2e", what, tw.Name, d)
		}
	}
	t.Logf("%s: worst tensor %s, max rel diff %.2e", what, worstName, worst)
}

// TestBackwardMatchesCPU compares the gradients of every tensor, for the
// mean loss and for per-position weights (as used by RL), accumulated over
// two calls.
func TestBackwardMatchesCPU(t *testing.T) {
	dev := openDev(t)
	if err := dev.SetTF32(false); err != nil {
		t.Fatal(err)
	}
	cpu, B, T := testModel(t)
	cfg := cpu.Cfg
	r := rand.New(rand.NewPCG(10, 11))
	g, err := New(dev, cfg, B, T)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Free()
	if err := g.SetParams(cpu.P); err != nil {
		t.Fatal(err)
	}
	if err := g.ZeroGrad(); err != nil {
		t.Fatal(err)
	}
	cpu.ZeroGrad()
	for pass, weighted := range []bool{false, true} {
		x, y := randTokens(r, B*T, cfg.Vocab), randTokens(r, B*T, cfg.Vocab)
		y[3], y[50] = -1, -1
		var w []float32
		if weighted {
			w = make([]float32, B*T)
			for i := range w {
				w[i] = float32(r.NormFloat64()) / float32(B*T)
			}
		}
		cpu.Forward(x, B, T)
		cpu.Loss(y)
		cpu.Backward(y, w)
		if _, err := g.Forward(x, y); err != nil {
			t.Fatal(err)
		}
		if err := g.Backward(y, w); err != nil {
			t.Fatal(err)
		}
		got := model.NewParams(cfg)
		if err := g.Grads(got); err != nil {
			t.Fatal(err)
		}
		compareParams(t, fmt.Sprintf("gradients after pass %d", pass+1), got, cpu.G, 1e-4)
	}
}

// TestTrainingMatchesCPU runs several AdamW steps (with clipping) on both
// and compares parameters, optimizer moments and losses.
func TestTrainingMatchesCPU(t *testing.T) {
	dev := openDev(t)
	if err := dev.SetTF32(false); err != nil {
		t.Fatal(err)
	}
	cpu, B, T := testModel(t)
	cfg := cpu.Cfg
	g, err := New(dev, cfg, B, T)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Free()
	if err := g.SetParams(cpu.P); err != nil {
		t.Fatal(err)
	}
	copt := model.NewAdamW(cpu.P)
	gopt := model.NewAdamW(model.NewParams(cfg)) // only its state is used
	if err := g.SetOptimizer(gopt); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(12, 13))
	for step := 0; step < 5; step++ {
		x, y := randTokens(r, B*T, cfg.Vocab), randTokens(r, B*T, cfg.Vocab)
		cpu.Forward(x, B, T)
		cl := cpu.Loss(y)
		cpu.ZeroGrad()
		cpu.Backward(y, nil)
		cn := copt.Update(cpu.G, 1e-2, 0.5) // large lr + clipping: differences would show
		gl, err := g.Forward(x, y)
		if err != nil {
			t.Fatal(err)
		}
		if err := g.ZeroGrad(); err != nil {
			t.Fatal(err)
		}
		if err := g.Backward(y, nil); err != nil {
			t.Fatal(err)
		}
		gn, err := g.Update(1e-2, 0.5)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("step %d: loss GPU %.6f CPU %.6f, grad norm GPU %.6f CPU %.6f", step+1, gl, cl, gn, cn)
		if math.Abs(float64(gl-cl)) > 1e-4*float64(cl) || math.Abs(float64(gn-cn)) > 1e-4*float64(cn) {
			t.Errorf("step %d: loss/norm mismatch", step+1)
		}
	}
	got := model.NewParams(cfg)
	if err := g.GetParams(got); err != nil {
		t.Fatal(err)
	}
	// The key bias has an exactly zero true gradient (softmax ignores a
	// constant added to all scores of a row), so its gradient is rounding
	// noise (~1e-12), which Adam rescales into full-size random steps that
	// differ between CPU and GPU. Leave it out of the comparison.
	want := model.NewParams(cfg)
	want.CopyFrom(cpu.P)
	for l := range want.Layers {
		C := cfg.Dim
		clear(want.Layers[l].QKVB.Data[C : 2*C])
		clear(got.Layers[l].QKVB.Data[C : 2*C])
	}
	// Adam divides by the gradient's own magnitude, so elements whose
	// gradient is close to zero turn tiny rounding differences into visible
	// ones; allow a little more than for the gradients themselves.
	compareParams(t, "parameters after 5 steps", got, want, 3e-4)
	if err := g.GetOptimizer(gopt); err != nil {
		t.Fatal(err)
	}
	if gopt.Step != copt.Step {
		t.Errorf("optimizer step %d, CPU %d", gopt.Step, copt.Step)
	}
	if d := maxRelDiff(gopt.M, copt.M); d > 1e-4 {
		t.Errorf("first moments differ: %.2e", d)
	}
	if d := maxRelDiff(gopt.V, copt.V); d > 1e-3 {
		t.Errorf("second moments differ: %.2e", d)
	}
}

// BenchmarkTrainStep measures a full training step (forward, backward,
// AdamW) at batch 32 for the presets, in tokens per second.
func BenchmarkTrainStep(b *testing.B) {
	dev := openDev(b)
	for _, preset := range []string{"small", "base"} {
		for _, tf32 := range []bool{false, true} {
			name := preset + "/fp32"
			if tf32 {
				name = preset + "/tf32"
			}
			b.Run(name, func(b *testing.B) {
				cfg := model.Presets[preset]
				cfg.Vocab = 4096
				cpu, _ := model.New(cfg, 1)
				B, T := 32, cfg.Ctx
				g, err := New(dev, cfg, B, T)
				if err != nil {
					b.Fatal(err)
				}
				defer g.Free()
				g.SetParams(cpu.P)
				g.SetOptimizer(model.NewAdamW(cpu.P))
				dev.SetTF32(tf32)
				r := rand.New(rand.NewPCG(1, 2))
				x, y := randTokens(r, B*T, cfg.Vocab), randTokens(r, B*T, cfg.Vocab)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := g.Forward(x, y); err != nil {
						b.Fatal(err)
					}
					g.ZeroGrad()
					if err := g.Backward(y, nil); err != nil {
						b.Fatal(err)
					}
					if _, err := g.Update(1e-3, 1); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(B*T*b.N)/b.Elapsed().Seconds(), "tok/s")
				b.ReportMetric(float64(g.MemoryBytes())/(1<<20), "MB")
			})
		}
	}
}

// TestShortSequences runs a model built for T=37 on sequences of length
// 20 (as RL does while rollouts grow) and compares forward, last-position
// probabilities and gradients with the CPU.
func TestShortSequences(t *testing.T) {
	dev := openDev(t)
	if err := dev.SetTF32(false); err != nil {
		t.Fatal(err)
	}
	cpu, B, Tmax := testModel(t)
	cfg := cpu.Cfg
	g, err := New(dev, cfg, B, Tmax)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Free()
	if err := g.SetParams(cpu.P); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(20, 21))
	// a full-length pass first, so stale activations would show up
	if _, err := g.Forward(randTokens(r, B*Tmax, cfg.Vocab), randTokens(r, B*Tmax, cfg.Vocab)); err != nil {
		t.Fatal(err)
	}
	T := 20
	x, y := randTokens(r, B*T, cfg.Vocab), randTokens(r, B*T, cfg.Vocab)
	w := make([]float32, B*T)
	for i := range w {
		w[i] = float32(r.NormFloat64()) / float32(B*T)
	}
	cpu.Forward(x, B, T)
	cl := cpu.Loss(y)
	gl, err := g.ForwardT(x, y, T)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(gl-cl)) > 1e-5*float64(cl) {
		t.Errorf("loss %g, CPU %g", gl, cl)
	}
	V := cfg.Vocab
	last := make([]float32, B*V)
	if err := g.LastProbs(last); err != nil {
		t.Fatal(err)
	}
	for b := 0; b < B; b++ {
		want := cpu.Acts.Probs[(b*T+T-1)*V : (b*T+T)*V]
		if d := maxRelDiff(last[b*V:(b+1)*V], want); d > 1e-4 {
			t.Errorf("last probs of sequence %d: max rel diff %g", b, d)
		}
	}
	cpu.ZeroGrad()
	cpu.Backward(y, w)
	if err := g.ZeroGrad(); err != nil {
		t.Fatal(err)
	}
	if err := g.Backward(y, w); err != nil {
		t.Fatal(err)
	}
	got := model.NewParams(cfg)
	if err := g.Grads(got); err != nil {
		t.Fatal(err)
	}
	compareParams(t, "gradients at T=20", got, cpu.G, 1e-4)
}
