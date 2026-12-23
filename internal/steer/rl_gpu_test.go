//go:build cuda

package steer

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
)

// TestGPURLMatchesCPU runs RL with a trained checkpoint (if present, see testCheckpoint)
// on CPU and GPU (FP32) with the same seed: the sampled rollouts, their
// log-probabilities and the updates must agree.
func TestGPURLMatchesCPU(t *testing.T) {
	ckpt, runs := testCheckpoint()
	ck, p, _, err := model.Load(ckpt)
	if err != nil {
		t.Skip("no trained checkpoint:", err)
	}
	tok, err := bpe.Load(filepath.Join(runs, ck.DataDir, data.TokenizerFile))
	if err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(filepath.Join(runs, ck.DataDir)); err != nil {
		t.Skip(err)
	}
	opts := RLOptions{Batch: 8, GenLen: 16, LR: 1e-4, Prompts: []string{"Ráno jsem vstal a", "Policie oznámila, že"}, Seed: 3}
	mk := func(gpu bool) *RL {
		q := model.NewParams(ck.Config)
		q.CopyFrom(p)
		rl, err := NewRL(model.FromParams(ck.Config, q), tok, nil, opts)
		if err != nil {
			t.Fatal(err)
		}
		if gpu {
			if err := rl.UseGPU(false); err != nil {
				t.Skip(err)
			}
		}
		t.Cleanup(rl.Close)
		return rl
	}
	cpu, gpu := mk(false), mk(true)
	reward := func(r *Rollout) float32 { return float32(len(r.Text) % 7) } // any deterministic score
	var tc, tg time.Duration
	for step := 0; step < 3; step++ {
		s := time.Now()
		rc, err := cpu.Rollouts()
		if err != nil {
			t.Fatal(err)
		}
		tc += time.Since(s)
		s = time.Now()
		rg, err := gpu.Rollouts()
		if err != nil {
			t.Fatal(err)
		}
		tg += time.Since(s)
		rewards := make([]float32, len(rc))
		for i := range rc {
			if len(rc[i].Tokens) != len(rg[i].Tokens) {
				t.Fatalf("step %d rollout %d: lengths differ", step, i)
			}
			for j := range rc[i].Tokens {
				if rc[i].Tokens[j] != rg[i].Tokens[j] {
					t.Fatalf("step %d rollout %d: token %d differs (%q vs %q)", step, i, j, rc[i].Text, rg[i].Text)
				}
			}
			for j := range rc[i].LogP {
				if math.Abs(float64(rc[i].LogP[j]-rg[i].LogP[j])) > 1e-3 || math.Abs(float64(rc[i].LogPRef[j]-rg[i].LogPRef[j])) > 1e-3 {
					t.Fatalf("step %d rollout %d: log-probs differ at %d", step, i, j)
				}
			}
			rewards[i] = reward(rc[i])
		}
		s = time.Now()
		sc, err := cpu.Update(rc, rewards)
		if err != nil {
			t.Fatal(err)
		}
		tc += time.Since(s)
		s = time.Now()
		sg, err := gpu.Update(rg, rewards)
		if err != nil {
			t.Fatal(err)
		}
		tg += time.Since(s)
		t.Logf("step %d: KL CPU %.5f GPU %.5f, grad norm CPU %.5f GPU %.5f", step+1, sc.MeanKL, sg.MeanKL, sc.GradNorm, sg.GradNorm)
		if math.Abs(float64(sc.GradNorm-sg.GradNorm)) > 1e-3*float64(sc.GradNorm) {
			t.Errorf("step %d: grad norm differs", step+1)
		}
	}
	t.Logf("3 RL updates (8 rollouts × 16 tokens): CPU %v, GPU %v", tc.Round(time.Millisecond), tg.Round(time.Millisecond))
	// the synced policy weights must match too
	if err := gpu.Sync(); err != nil {
		t.Fatal(err)
	}
	var d float64
	for i, v := range cpu.Policy.P.All {
		d = math.Max(d, math.Abs(float64(v-gpu.Policy.P.All[i])))
	}
	if d > 1e-4 {
		t.Errorf("policy weights differ by %g after 3 updates", d)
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
