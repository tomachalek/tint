//go:build cuda

package train

import (
	"fmt"

	"tint/internal/gpu"
	"tint/internal/gpumodel"
)

// gpuBackend trains a copy of the model on the GPU.
type gpuBackend struct {
	t   *Trainer
	dev *gpu.Device
	m   *gpumodel.Model
}

func newGPUBackend(t *Trainer, tf32 bool) (backend, error) {
	dev, err := gpu.Open()
	if err != nil {
		return nil, err
	}
	if err := dev.SetTF32(tf32); err != nil {
		dev.Close()
		return nil, err
	}
	m, err := gpumodel.New(dev, t.Model.Cfg, t.Opts.Batch, t.Model.Cfg.Ctx)
	if err == nil {
		err = m.SetParams(t.Model.P)
	}
	if err == nil {
		err = m.SetOptimizer(t.Opt)
	}
	if err != nil {
		if m != nil {
			m.Free()
		}
		dev.Close()
		return nil, err
	}
	return &gpuBackend{t: t, dev: dev, m: m}, nil
}

func (b *gpuBackend) step(x, y []int32, lr, clip float32) (float32, float32, error) {
	// the host weights are only touched in sync, which holds t.mu; holding it
	// here too keeps a concurrent Snapshot from reading mid-update
	b.t.mu.Lock()
	defer b.t.mu.Unlock()
	loss, err := b.m.Forward(x, y)
	if err != nil {
		return 0, 0, err
	}
	if err := b.m.ZeroGrad(); err != nil {
		return 0, 0, err
	}
	if err := b.m.Backward(y, nil); err != nil {
		return 0, 0, err
	}
	gn, err := b.m.Update(lr, clip)
	return loss, gn, err
}

func (b *gpuBackend) eval(x, y []int32) (float32, error) {
	b.t.mu.Lock()
	defer b.t.mu.Unlock()
	return b.m.Forward(x, y)
}

func (b *gpuBackend) sync() error {
	if err := b.m.GetParams(b.t.Model.P); err != nil {
		return err
	}
	return b.m.GetOptimizer(b.t.Opt)
}

func (b *gpuBackend) close() {
	b.m.Free()
	b.dev.Close()
}

func (b *gpuBackend) describe() string {
	prec := "FP32"
	if b.dev.TF32() {
		prec = "TF32"
	}
	return fmt.Sprintf("GPU %s (%s, %.0f MB)", b.dev.Name(), prec, float64(b.m.MemoryBytes())/(1<<20))
}
