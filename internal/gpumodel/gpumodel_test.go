//go:build cuda

package gpumodel

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"

	"tint/internal/data"
	"tint/internal/gpu"
	"tint/internal/model"
)

func openDev(t testing.TB) *gpu.Device {
	t.Helper()
	d, err := gpu.Open()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(d.Close)
	return d
}

func randTokens(r *rand.Rand, n, v int) []int32 {
	s := make([]int32, n)
	for i := range s {
		s[i] = int32(r.IntN(v))
	}
	return s
}

func download(t *testing.T, b *gpu.Buf) []float32 {
	t.Helper()
	s := make([]float32, b.Len())
	if err := b.Download(s); err != nil {
		t.Fatal(err)
	}
	return s
}

// maxRelDiff returns max |a-b| / (max |b| + eps) over the slices.
func maxRelDiff(a, b []float32) float64 {
	var d, s float64
	for i := range a {
		d = math.Max(d, math.Abs(float64(a[i]-b[i])))
		s = math.Max(s, math.Abs(float64(b[i])))
	}
	return d / (s + 1e-6)
}

// TestForwardMatchesCPU runs the same random model on CPU and GPU, with
// awkward sizes (T not a multiple of 32, head size 16, odd vocab), and
// compares activations, probabilities and the loss.
func TestForwardMatchesCPU(t *testing.T) {
	dev := openDev(t)
	cfg := model.Config{Vocab: 301, Dim: 48, Layers: 2, Heads: 3, Ctx: 40, FFN: 100}
	B, T := 3, 37
	cpu, err := model.New(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	// non-trivial layer norm parameters and biases
	r := rand.New(rand.NewPCG(5, 6))
	for _, tn := range cpu.P.Tensors {
		if !tn.Decay {
			for i := range tn.Data {
				tn.Data[i] += float32(r.NormFloat64() * 0.1)
			}
		}
	}
	x, y := randTokens(r, B*T, cfg.Vocab), randTokens(r, B*T, cfg.Vocab)
	y[5], y[40] = -1, -1 // ignored positions
	cpu.Forward(x, B, T)
	want := cpu.Loss(y)

	g, err := New(dev, cfg, B, T)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Free()
	if err := g.SetParams(cpu.P); err != nil {
		t.Fatal(err)
	}
	for _, tf32 := range []bool{false, true} {
		if err := dev.SetTF32(tf32); err != nil {
			t.Fatal(err)
		}
		tol := 1e-4
		if tf32 {
			tol = 1e-2
		}
		got, err := g.Forward(x, y)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("tf32=%v: loss GPU %.6f, CPU %.6f", tf32, got, want)
		if math.Abs(float64(got-want)) > tol*float64(want) {
			t.Errorf("tf32=%v: loss %g, CPU %g", tf32, got, want)
		}
		a := cpu.Acts
		checks := []struct {
			name string
			gpu  *gpu.Buf
			cpu  []float32
		}{
			{"encoded", g.encoded, a.Encoded},
			{"ln1", g.layers[0].ln1, a.Layers[0].LN1},
			{"qkv", g.layers[0].qkv, a.Layers[0].QKV},
			{"att", g.layers[0].att, a.Layers[0].Att},
			{"atty", g.layers[0].atty, a.Layers[0].Atty},
			{"fchGelu", g.layers[1].fchGelu, a.Layers[1].FCHGelu},
			{"res3", g.layers[1].res3, a.Layers[1].Res3},
			{"lnf", g.lnf, a.LNF},
			{"probs", g.logits, a.Probs},
		}
		for _, c := range checks {
			d := maxRelDiff(download(t, c.gpu), c.cpu)
			t.Logf("tf32=%v: %-8s max rel diff %.2e", tf32, c.name, d)
			if d > tol {
				t.Errorf("tf32=%v: %s differs from CPU: max rel diff %g", tf32, c.name, d)
			}
		}
	}
}

// TestCheckpointLoss evaluates a trained checkpoint (if present, see testCheckpoint) on
// validation data on both CPU and GPU.
func TestCheckpointLoss(t *testing.T) {
	ckpt, runs := testCheckpoint()
	if _, err := os.Stat(ckpt); err != nil {
		t.Skip("no trained checkpoint")
	}
	dev := openDev(t)
	ck, p, _, err := model.Load(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	toks, err := data.ReadTokens(filepath.Join(runs, ck.DataDir, data.ValFile))
	if err != nil {
		t.Skip(err)
	}
	cfg := ck.Config
	B, T := 32, cfg.Ctx
	x, y := make([]int32, B*T), make([]int32, B*T)
	for i := range x {
		x[i], y[i] = int32(toks[i]), int32(toks[i+1])
	}
	cpu := model.FromParams(cfg, p)
	cpu.Forward(x, B, T) // warm-up (allocates activations)
	start := time.Now()
	cpu.Forward(x, B, T)
	want := cpu.Loss(y)
	cpuTime := time.Since(start)

	g, err := New(dev, cfg, B, T)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Free()
	if err := g.SetParams(p); err != nil {
		t.Fatal(err)
	}
	for _, tf32 := range []bool{false, true} {
		dev.SetTF32(tf32)
		g.Forward(x, y) // warm-up
		const reps = 20
		start = time.Now()
		var got float32
		for i := 0; i < reps; i++ {
			if got, err = g.Forward(x, y); err != nil {
				t.Fatal(err)
			}
		}
		gpuTime := time.Since(start) / reps
		t.Logf("tf32=%v: val loss GPU %.6f, CPU %.6f; forward of %d tokens: GPU %v, CPU %v (%.0f×)",
			tf32, got, want, B*T, gpuTime, cpuTime, cpuTime.Seconds()/gpuTime.Seconds())
		if math.Abs(float64(got-want)) > 2e-3*float64(want) {
			t.Errorf("tf32=%v: loss %g, CPU %g", tf32, got, want)
		}
	}
}

// testCheckpoint returns a trained checkpoint for the tests that need one:
// $TINT_TEST_CKPT, or runs/test-small.ckpt (e.g. a symlink to a "small"
// model), and the directory its data directory is relative to.
func testCheckpoint() (ckpt, base string) {
	ckpt = os.Getenv("TINT_TEST_CKPT")
	if ckpt == "" {
		ckpt = "../../runs/test-small.ckpt"
	}
	return ckpt, filepath.Dir(ckpt)
}
