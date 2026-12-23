//go:build cuda

package steer

import (
	"fmt"

	"tint/internal/gpu"
	"tint/internal/gpumodel"
)

// gpuRL keeps policy (with gradients and AdamW state) and the frozen
// reference model on the GPU.
type gpuRL struct {
	r        *RL
	dev      *gpu.Device
	pol, ref *gpumodel.Model
}

func newGPURL(r *RL, tf32 bool) (rlEngine, error) {
	dev, err := gpu.Open()
	if err != nil {
		return nil, err
	}
	e := &gpuRL{r: r, dev: dev}
	fail := func(err error) (rlEngine, error) {
		e.close()
		return nil, err
	}
	if err := dev.SetTF32(tf32); err != nil {
		return fail(err)
	}
	cfg, B := r.Policy.Cfg, r.Opts.Batch
	if e.pol, err = gpumodel.New(dev, cfg, B, cfg.Ctx); err != nil {
		return fail(err)
	}
	if e.ref, err = gpumodel.New(dev, cfg, B, cfg.Ctx); err != nil {
		return fail(err)
	}
	if err := e.pol.SetParams(r.Policy.P); err != nil {
		return fail(err)
	}
	if err := e.pol.SetOptimizer(r.Opt); err != nil {
		return fail(err)
	}
	if err := e.ref.SetParams(r.Ref.P); err != nil {
		return fail(err)
	}
	return e, nil
}

func (e *gpuRL) check(B int) error {
	if B != e.pol.B {
		return fmt.Errorf("steer: GPU RL was set up for batch %d, got %d", e.pol.B, B)
	}
	return nil
}

func (e *gpuRL) lastProbs(x []int32, B, L int, pol, ref []float32) error {
	if err := e.check(B); err != nil {
		return err
	}
	if _, err := e.pol.ForwardT(x, nil, L); err != nil {
		return err
	}
	if err := e.pol.LastProbs(pol); err != nil {
		return err
	}
	if _, err := e.ref.ForwardT(x, nil, L); err != nil {
		return err
	}
	return e.ref.LastProbs(ref)
}

func (e *gpuRL) update(x, y []int32, w []float32, B, L int, lr, clip float32) (float32, error) {
	if err := e.check(B); err != nil {
		return 0, err
	}
	if _, err := e.pol.ForwardT(x, y, L); err != nil {
		return 0, err
	}
	if err := e.pol.ZeroGrad(); err != nil {
		return 0, err
	}
	if err := e.pol.Backward(y, w); err != nil {
		return 0, err
	}
	return e.pol.Update(lr, clip)
}

func (e *gpuRL) sync() error {
	if err := e.pol.GetParams(e.r.Policy.P); err != nil {
		return err
	}
	return e.pol.GetOptimizer(e.r.Opt)
}

func (e *gpuRL) close() {
	if e.pol != nil {
		e.pol.Free()
	}
	if e.ref != nil {
		e.ref.Free()
	}
	e.dev.Close()
}

func (e *gpuRL) describe() string {
	prec := "FP32"
	if e.dev.TF32() {
		prec = "TF32"
	}
	return fmt.Sprintf("GPU %s (%s)", e.dev.Name(), prec)
}
