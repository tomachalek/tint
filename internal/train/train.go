// Package train runs (and lets a GUI control) the training loop.
package train

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
)

// Options configures a training run.
type Options struct {
	DataDir    string
	Checkpoint string // output path; also resumed from if it exists and Resume is set
	Resume     bool
	InitFrom   string // start from these weights (fine-tuning) instead of random init
	// LoadInit reads InitFrom (default: model.Load); the CLI passes a
	// loader that also accepts model packages.
	LoadInit    func(path string) (model.Checkpoint, *model.Params, error)
	Preset      string
	Model       model.Config // overrides the preset when Dim > 0
	Batch       int
	Steps       int // total optimizer steps (for the LR schedule)
	LR          float32
	MinLRFrac   float32
	Warmup      int
	Clip        float32
	WeightDecay float32
	// Filter restricts training windows to documents matching a structural
	// attribute filter (subcorpus fine-tuning), e.g. "genre=auto".
	Filter       string
	EvalEvery    int
	EvalBatches  int
	SampleEvery  int
	SaveEvery    int
	SamplePrompt string
	Seed         uint64
	// GPU trains on the NVIDIA GPU (needs a binary built with "make cuda").
	GPU bool
	// FP32 disables TF32 tensor-core math on the GPU (slower, exact float32).
	FP32 bool
}

// Defaults fills unset fields.
func (o *Options) Defaults() {
	if o.Preset == "" {
		o.Preset = "small"
	}
	if o.Batch == 0 {
		o.Batch = 16
	}
	if o.Steps == 0 {
		o.Steps = 20000
	}
	if o.LR == 0 {
		o.LR = 1e-3
	}
	if o.MinLRFrac == 0 {
		o.MinLRFrac = 0.1
	}
	if o.Warmup == 0 {
		o.Warmup = min(500, o.Steps/10)
	}
	if o.Clip == 0 {
		o.Clip = 1
	}
	if o.WeightDecay == 0 {
		o.WeightDecay = 0.1
	}
	if o.EvalEvery == 0 {
		o.EvalEvery = 250
	}
	if o.EvalBatches == 0 {
		o.EvalBatches = 20
	}
	if o.SampleEvery == 0 {
		o.SampleEvery = 500
	}
	if o.SaveEvery == 0 {
		o.SaveEvery = 1000
	}
	if o.Seed == 0 {
		o.Seed = 1337
	}
}

// Metrics is reported after every step.
type Metrics struct {
	Step      int
	Steps     int
	Loss      float32
	ValLoss   float32 // NaN unless evaluated at this step
	LR        float32
	GradNorm  float32
	TokPerSec float64
	Tokens    int64 // tokens processed in this run
	Sample    string
	Saved     bool
	Elapsed   time.Duration
}

// Trainer owns the model being trained.
type Trainer struct {
	Opts  Options
	Tok   *bpe.Tokenizer
	Model *model.Model
	Opt   *model.AdamW
	Step  int

	train  *data.Loader
	val    []uint16
	mu     sync.Mutex // guards Model.P and Opt during updates and GPU syncs
	paused atomic.Bool
	be     backend
}

// New prepares a trainer: loads the data and tokenizer, then creates,
// resumes or initialises the model.
func New(o Options) (*Trainer, error) {
	o.Defaults()
	tok, err := bpe.Load(filepath.Join(o.DataDir, data.TokenizerFile))
	if err != nil {
		return nil, err
	}
	toks, err := data.ReadTokens(filepath.Join(o.DataDir, data.TrainFile))
	if err != nil {
		return nil, err
	}
	val, err := data.ReadTokens(filepath.Join(o.DataDir, data.ValFile))
	if err != nil {
		return nil, err
	}
	t := &Trainer{Opts: o, Tok: tok, val: val}

	var spans []data.Span
	if o.Filter != "" {
		f, err := data.ParseFilter(o.Filter)
		if err != nil {
			return nil, err
		}
		docs, err := data.ReadDocs(o.DataDir)
		if err != nil {
			return nil, err
		}
		spans = data.Spans(docs, "train", f)
		if len(spans) == 0 {
			return nil, fmt.Errorf("train: filter %q matches no training documents", o.Filter)
		}
		if vs := data.Spans(docs, "val", f); len(vs) > 0 {
			var sub []uint16
			for _, s := range vs {
				sub = append(sub, val[s.Off:s.Off+s.Len]...)
			}
			t.val = sub
		}
	}

	var ck model.Checkpoint
	resume := o.Resume && o.Checkpoint != ""
	if resume {
		if _, err := os.Stat(o.Checkpoint); err != nil {
			resume = false
		}
	}
	switch {
	case resume:
		c, p, opt, err := model.Load(o.Checkpoint)
		if err != nil {
			return nil, err
		}
		ck = c
		t.Model = model.FromParams(c.Config, p)
		t.Opt = opt
		t.Step = c.Step
	case o.InitFrom != "":
		load := o.LoadInit
		if load == nil {
			load = func(path string) (model.Checkpoint, *model.Params, error) {
				c, p, _, err := model.Load(path)
				return c, p, err
			}
		}
		c, p, err := load(o.InitFrom)
		if err != nil {
			return nil, err
		}
		ck = c
		t.Model = model.FromParams(c.Config, p)
	default:
		cfg := o.Model
		if cfg.Dim == 0 {
			var ok bool
			cfg, ok = model.Presets[o.Preset]
			if !ok {
				return nil, fmt.Errorf("train: unknown preset %q", o.Preset)
			}
		}
		cfg.Vocab = tok.VocabSize()
		m, err := model.New(cfg, o.Seed)
		if err != nil {
			return nil, err
		}
		t.Model = m
		ck.TokHash = tok.Hash()
	}
	if ck.TokHash != "" && ck.TokHash != tok.Hash() {
		return nil, fmt.Errorf("train: checkpoint was trained with a different tokenizer")
	}
	if t.Model.Cfg.Vocab != tok.VocabSize() {
		return nil, fmt.Errorf("train: model vocab %d != tokenizer vocab %d", t.Model.Cfg.Vocab, tok.VocabSize())
	}
	if t.Opt == nil {
		t.Opt = model.NewAdamW(t.Model.P)
	} else {
		t.Opt.Bind(t.Model.P)
	}
	t.Opt.WeightDecay = o.WeightDecay
	T := t.Model.Cfg.Ctx
	if len(toks) < T+2 {
		return nil, fmt.Errorf("train: only %d training tokens, need at least %d", len(toks), T+2)
	}
	if len(t.val) < T+2 {
		t.val = toks[len(toks)-min(len(toks), 10*T):]
	}
	t.train = data.NewLoader(toks, spans, o.Seed+uint64(t.Step))
	if o.GPU {
		if t.be, err = newGPUBackend(t, !o.FP32); err != nil {
			return nil, err
		}
	} else {
		t.be = newCPUBackend(t)
	}
	return t, nil
}

// Device describes where training runs, e.g. "CPU, 12 threads".
func (t *Trainer) Device() string { return t.be.describe() }

// Close releases the device resources (GPU memory). The trainer must not
// be used afterwards.
func (t *Trainer) Close() {
	if t.be != nil {
		t.be.close()
		t.be = nil
	}
}

// Pause / Resume control a running loop.
func (t *Trainer) Pause()       { t.paused.Store(true) }
func (t *Trainer) Unpause()     { t.paused.Store(false) }
func (t *Trainer) Paused() bool { return t.paused.Load() }

// Snapshot returns a copy of the current weights (safe while training).
func (t *Trainer) Snapshot() *model.Model {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.be != nil {
		t.be.sync() // on failure the snapshot is merely older
	}
	return t.Model.Clone()
}

// evaluate returns the mean validation loss on the training device.
func (t *Trainer) evaluate(batches int) (float32, error) {
	B, T := t.Opts.Batch, t.Model.Cfg.Ctx
	l := data.NewLoader(t.val, nil, 42) // same windows as Evaluate
	x, y := make([]int32, B*T), make([]int32, B*T)
	var sum float64
	for i := 0; i < batches; i++ {
		l.Batch(B, T, x, y)
		loss, err := t.be.eval(x, y)
		if err != nil {
			return 0, err
		}
		sum += float64(loss)
	}
	return float32(sum / float64(batches)), nil
}

// Evaluate returns the mean loss of m over fixed validation windows.
func (t *Trainer) Evaluate(m *model.Model, batches int) float32 {
	B, T := t.Opts.Batch, m.Cfg.Ctx
	l := data.NewLoader(t.val, nil, 42) // same windows every time
	x, y := make([]int32, B*T), make([]int32, B*T)
	var sum float64
	for i := 0; i < batches; i++ {
		l.Batch(B, T, x, y)
		m.Forward(x, B, T)
		sum += float64(m.Loss(y))
	}
	return float32(sum / float64(batches))
}

// Sample generates a short continuation of prompt with model m.
func Sample(tok *bpe.Tokenizer, m *model.Model, prompt string, n int, rng *rand.Rand) string {
	ids := []int32{tok.Special(bpe.DocToken)}
	ids = append(ids, tok.Encode(prompt)...)
	out := m.Generate(ids, n, model.DefaultSampleOpts(), rng, tok.Special(bpe.DocToken), nil)
	return tok.Decode(out[1:])
}

// Save writes a checkpoint including optimizer state.
func (t *Trainer) Save(path string) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.be != nil {
		if err := t.be.sync(); err != nil {
			return err
		}
	}
	ck := model.Checkpoint{Config: t.Model.Cfg, Step: t.Step, TokHash: t.Tok.Hash(), DataDir: t.Opts.DataDir}
	return model.Save(path, ck, t.Model.P, t.Opt)
}

// Run trains until Steps is reached or ctx is cancelled. fn receives
// metrics after every step (it runs on the training goroutine; keep it fast).
func (t *Trainer) Run(ctx context.Context, fn func(Metrics)) error {
	o := t.Opts
	m := t.Model
	B, T := o.Batch, m.Cfg.Ctx
	x, y := make([]int32, B*T), make([]int32, B*T)
	// inference model sharing the weights but with its own buffers
	infer := model.FromParams(m.Cfg, m.P)
	rng := rand.New(rand.NewPCG(o.Seed, 99))
	start := time.Now()
	last := time.Now()
	var tokens int64
	for t.Step < o.Steps {
		if err := ctx.Err(); err != nil {
			break
		}
		if t.paused.Load() {
			time.Sleep(50 * time.Millisecond)
			last = time.Now()
			continue
		}
		t.train.Batch(B, T, x, y)
		lr := model.CosineLR(t.Step, o.Warmup, o.Steps, o.LR, o.MinLRFrac)
		loss, gn, err := t.be.step(x, y, lr, o.Clip)
		if err != nil {
			return err
		}
		t.mu.Lock()
		t.Step++
		t.mu.Unlock()
		tokens += int64(B * T)
		now := time.Now()
		met := Metrics{Step: t.Step, Steps: o.Steps, Loss: loss, ValLoss: float32(math.NaN()), LR: lr, GradNorm: gn,
			TokPerSec: float64(B*T) / now.Sub(last).Seconds(), Tokens: tokens, Elapsed: now.Sub(start)}
		if math.IsNaN(float64(loss)) {
			return fmt.Errorf("train: loss is NaN at step %d", t.Step)
		}
		if t.Step%o.EvalEvery == 0 || t.Step == o.Steps {
			if met.ValLoss, err = t.evaluate(o.EvalBatches); err != nil {
				return err
			}
		}
		if t.Step%o.SampleEvery == 0 || t.Step == o.Steps {
			t.mu.Lock()
			err := t.be.sync() // sampling runs on the CPU with the host weights
			t.mu.Unlock()
			if err != nil {
				return err
			}
			met.Sample = Sample(t.Tok, infer, o.SamplePrompt, 60, rng)
		}
		if o.Checkpoint != "" && (t.Step%o.SaveEvery == 0 || t.Step == o.Steps) {
			if err := t.Save(o.Checkpoint); err != nil {
				return err
			}
			met.Saved = true
		}
		last = time.Now()
		if fn != nil {
			fn(met)
		}
	}
	if o.Checkpoint != "" {
		return t.Save(o.Checkpoint)
	}
	return nil
}
