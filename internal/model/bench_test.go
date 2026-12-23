package model

import (
	"math/rand/v2"
	"testing"
)

// BenchmarkTrainStepSmall measures one forward+backward+update of the
// "small" preset with batch 16.
func BenchmarkTrainStepSmall(b *testing.B) {
	cfg := Presets["small"]
	cfg.Vocab = 4096
	m, _ := New(cfg, 1)
	opt := NewAdamW(m.P)
	r := rand.New(rand.NewPCG(1, 2))
	B, T := 16, cfg.Ctx
	x, y := randTokens(r, B*T, cfg.Vocab), randTokens(r, B*T, cfg.Vocab)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m.Forward(x, B, T)
		m.Loss(y)
		m.ZeroGrad()
		m.Backward(y, nil)
		opt.Update(m.G, 1e-3, 1)
	}
	b.ReportMetric(float64(B*T*b.N)/b.Elapsed().Seconds(), "tok/s")
}
