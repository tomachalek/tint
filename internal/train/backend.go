package train

import (
	"tint/internal/kern"
	"tint/internal/model"
)

// backend executes training steps on some device. The trainer's
// Model.P and Opt are the host copies of the weights and optimizer state;
// a GPU backend keeps its own copies and writes them back in sync.
// Callers hold t.mu around sync.
type backend interface {
	// step runs forward, backward and an AdamW update on one batch and
	// returns the training loss and the gradient norm.
	step(x, y []int32, lr, clip float32) (loss, gradNorm float32, err error)
	// eval returns the mean loss of one batch without updating anything.
	eval(x, y []int32) (float32, error)
	// sync copies the current weights and optimizer state to the host.
	sync() error
	close()
	describe() string
}

// cpuBackend trains t.Model in place.
type cpuBackend struct {
	t     *Trainer
	evalM *model.Model // shares the weights, has its own activations
}

func newCPUBackend(t *Trainer) *cpuBackend {
	return &cpuBackend{t: t, evalM: model.FromParams(t.Model.Cfg, t.Model.P)}
}

func (b *cpuBackend) step(x, y []int32, lr, clip float32) (float32, float32, error) {
	t, m := b.t, b.t.Model
	B, T := t.Opts.Batch, m.Cfg.Ctx
	m.Forward(x, B, T)
	loss := m.Loss(y)
	m.ZeroGrad()
	m.Backward(y, nil)
	t.mu.Lock()
	gn := t.Opt.Update(m.G, lr, clip)
	t.mu.Unlock()
	return loss, gn, nil
}

func (b *cpuBackend) eval(x, y []int32) (float32, error) {
	b.evalM.Forward(x, b.t.Opts.Batch, b.evalM.Cfg.Ctx)
	return b.evalM.Loss(y), nil
}

func (b *cpuBackend) sync() error { return nil }
func (b *cpuBackend) close()      {}
func (b *cpuBackend) describe() string {
	return "CPU, " + itoa(kern.Workers) + " threads"
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var d []byte
	for ; n > 0; n /= 10 {
		d = append([]byte{byte('0' + n%10)}, d...)
	}
	return string(d)
}
