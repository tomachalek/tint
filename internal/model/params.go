// Package model implements a small GPT-style decoder-only transformer with
// hand-written forward and backward passes (in the spirit of llm.c), an
// AdamW optimizer, sampling and checkpointing. All activations of the last
// forward pass are kept, so a GUI can inspect attention patterns, the
// residual stream and MLP neurons.
package model

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
)

// Config describes the network shape.
type Config struct {
	Vocab  int `json:"vocab"`  // V
	Dim    int `json:"dim"`    // C (d_model)
	Layers int `json:"layers"` // L
	Heads  int `json:"heads"`  // H
	Ctx    int `json:"ctx"`    // maximum sequence length T
	FFN    int `json:"ffn"`    // hidden size of the MLP
}

// Presets are named model sizes (Vocab is filled in from the tokenizer).
var Presets = map[string]Config{
	"tiny":  {Dim: 128, Layers: 3, Heads: 4, Ctx: 64, FFN: 512},
	"small": {Dim: 256, Layers: 4, Heads: 4, Ctx: 128, FFN: 1024},
	"base":  {Dim: 384, Layers: 6, Heads: 6, Ctx: 128, FFN: 1536},
	// larger models for big corpora (hundreds of millions of tokens; GPU)
	"medium": {Dim: 512, Layers: 8, Heads: 8, Ctx: 256, FFN: 2048},
	"large":  {Dim: 640, Layers: 10, Heads: 10, Ctx: 256, FFN: 2560},
}

// Validate checks the configuration.
func (c Config) Validate() error {
	switch {
	case c.Vocab <= 0 || c.Dim <= 0 || c.Layers <= 0 || c.Heads <= 0 || c.Ctx <= 0 || c.FFN <= 0:
		return fmt.Errorf("model: invalid config %+v", c)
	case c.Dim%c.Heads != 0:
		return fmt.Errorf("model: dim %d not divisible by heads %d", c.Dim, c.Heads)
	}
	return nil
}

// HeadDim is the per-head dimension.
func (c Config) HeadDim() int { return c.Dim / c.Heads }

// Tensor is a named view into the flat parameter buffer.
type Tensor struct {
	Name  string
	Shape []int
	Data  []float32
	Decay bool // subject to weight decay (matrices, not biases/norms)
	Off   int  // offset of Data within Params.All
}

// LayerParams holds the tensors of one transformer block.
type LayerParams struct {
	LN1W, LN1B *Tensor // [C]
	QKVW       *Tensor // [3C, C]
	QKVB       *Tensor // [3C]
	AttProjW   *Tensor // [C, C]
	AttProjB   *Tensor // [C]
	LN2W, LN2B *Tensor // [C]
	FCW        *Tensor // [F, C]
	FCB        *Tensor // [F]
	FCProjW    *Tensor // [C, F]
	FCProjB    *Tensor // [C]
}

// Params is the full parameter set (also used for gradients and optimizer
// moments, which share the same layout).
type Params struct {
	All     []float32
	Tensors []*Tensor
	WTE     *Tensor // [V, C] token embedding, tied with the output layer
	WPE     *Tensor // [T, C] position embedding
	Layers  []LayerParams
	LNFW    *Tensor // [C]
	LNFB    *Tensor // [C]
}

// NewParams allocates a zeroed parameter set for cfg.
func NewParams(cfg Config) *Params {
	p := &Params{}
	type spec struct {
		dst   **Tensor
		name  string
		shape []int
		decay bool
	}
	C, F := cfg.Dim, cfg.FFN
	specs := []spec{
		{&p.WTE, "wte", []int{cfg.Vocab, C}, true},
		{&p.WPE, "wpe", []int{cfg.Ctx, C}, false},
	}
	p.Layers = make([]LayerParams, cfg.Layers)
	for l := range p.Layers {
		lp := &p.Layers[l]
		n := func(s string) string { return fmt.Sprintf("h%d.%s", l, s) }
		specs = append(specs,
			spec{&lp.LN1W, n("ln1.w"), []int{C}, false},
			spec{&lp.LN1B, n("ln1.b"), []int{C}, false},
			spec{&lp.QKVW, n("attn.qkv.w"), []int{3 * C, C}, true},
			spec{&lp.QKVB, n("attn.qkv.b"), []int{3 * C}, false},
			spec{&lp.AttProjW, n("attn.proj.w"), []int{C, C}, true},
			spec{&lp.AttProjB, n("attn.proj.b"), []int{C}, false},
			spec{&lp.LN2W, n("ln2.w"), []int{C}, false},
			spec{&lp.LN2B, n("ln2.b"), []int{C}, false},
			spec{&lp.FCW, n("mlp.fc.w"), []int{F, C}, true},
			spec{&lp.FCB, n("mlp.fc.b"), []int{F}, false},
			spec{&lp.FCProjW, n("mlp.proj.w"), []int{C, F}, true},
			spec{&lp.FCProjB, n("mlp.proj.b"), []int{C}, false},
		)
	}
	specs = append(specs,
		spec{&p.LNFW, "lnf.w", []int{C}, false},
		spec{&p.LNFB, "lnf.b", []int{C}, false},
	)
	total := 0
	for _, s := range specs {
		total += prod(s.shape)
	}
	p.All = make([]float32, total)
	off := 0
	for _, s := range specs {
		n := prod(s.shape)
		t := &Tensor{Name: s.name, Shape: s.shape, Data: p.All[off : off+n : off+n], Decay: s.decay, Off: off}
		*s.dst = t
		p.Tensors = append(p.Tensors, t)
		off += n
	}
	return p
}

func prod(s []int) int {
	n := 1
	for _, v := range s {
		n *= v
	}
	return n
}

// Init fills the parameters GPT-2 style: N(0, 0.02) weights, residual
// projections scaled by 1/sqrt(2L), unit layer norm gains, zero biases.
func (p *Params) Init(cfg Config, seed uint64) {
	r := rand.New(rand.NewPCG(seed, 0x5eed))
	normal := func(t *Tensor, std float64) {
		for i := range t.Data {
			t.Data[i] = float32(r.NormFloat64() * std)
		}
	}
	ones := func(t *Tensor) {
		for i := range t.Data {
			t.Data[i] = 1
		}
	}
	clear(p.All)
	normal(p.WTE, 0.02)
	normal(p.WPE, 0.01)
	resid := 0.02 / math.Sqrt(2*float64(cfg.Layers))
	for _, lp := range p.Layers {
		ones(lp.LN1W)
		ones(lp.LN2W)
		normal(lp.QKVW, 0.02)
		normal(lp.AttProjW, resid)
		normal(lp.FCW, 0.02)
		normal(lp.FCProjW, resid)
	}
	ones(p.LNFW)
}

// CopyFrom copies parameter values from q (same config).
func (p *Params) CopyFrom(q *Params) { copy(p.All, q.All) }

// Tensor returns a tensor by name, or nil.
func (p *Params) Tensor(name string) *Tensor {
	for _, t := range p.Tensors {
		if t.Name == name {
			return t
		}
	}
	return nil
}

// NumParams returns the number of parameters of cfg.
func (c Config) NumParams() int {
	C, F := c.Dim, c.FFN
	perLayer := 2*C + 3*C*C + 3*C + C*C + C + 2*C + F*C + F + C*F + C
	return c.Vocab*C + c.Ctx*C + c.Layers*perLayer + 2*C
}

// Checkpoint metadata stored in the file header.
type Checkpoint struct {
	Config  Config            `json:"config"`
	Step    int               `json:"step"`
	TokHash string            `json:"tokenizer_hash"`
	DataDir string            `json:"data_dir,omitempty"`
	HasOpt  bool              `json:"has_optimizer"`
	Extra   map[string]string `json:"extra,omitempty"`
}

const magic = "TINTCKP1"

// Save writes the checkpoint header, parameters and (optionally) the
// optimizer moments m and v. The file is replaced atomically.
func Save(path string, ck Checkpoint, p *Params, opt *AdamW) error {
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(f, 1<<20)
	if err := Write(w, ck, p, opt); err != nil {
		f.Close()
		return err
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// Write writes a checkpoint to w (see Save).
func Write(w io.Writer, ck Checkpoint, p *Params, opt *AdamW) error {
	ck.HasOpt = opt != nil
	hdr, err := json.Marshal(ck)
	if err != nil {
		return err
	}
	if _, err := io.WriteString(w, magic); err != nil {
		return err
	}
	binary.Write(w, binary.LittleEndian, uint32(len(hdr)))
	w.Write(hdr)
	if err := binary.Write(w, binary.LittleEndian, p.All); err != nil {
		return err
	}
	if opt != nil {
		binary.Write(w, binary.LittleEndian, int64(opt.Step))
		binary.Write(w, binary.LittleEndian, opt.M)
		if err := binary.Write(w, binary.LittleEndian, opt.V); err != nil {
			return err
		}
	}
	return nil
}

// Load reads a checkpoint file. If it contains optimizer state, that is
// returned as well (otherwise opt is nil).
func Load(path string) (ck Checkpoint, p *Params, opt *AdamW, err error) {
	f, err := os.Open(path)
	if err != nil {
		return ck, nil, nil, err
	}
	defer f.Close()
	return Read(bufio.NewReaderSize(f, 1<<20))
}

// Read reads a checkpoint from r (see Load).
func Read(r io.Reader) (ck Checkpoint, p *Params, opt *AdamW, err error) {
	mg := make([]byte, len(magic))
	if _, err := io.ReadFull(r, mg); err != nil || string(mg) != magic {
		return ck, nil, nil, errors.New("model: not a tint checkpoint")
	}
	var n uint32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return ck, nil, nil, err
	}
	hdr := make([]byte, n)
	if _, err := io.ReadFull(r, hdr); err != nil {
		return ck, nil, nil, err
	}
	if err := json.Unmarshal(hdr, &ck); err != nil {
		return ck, nil, nil, err
	}
	if err := ck.Config.Validate(); err != nil {
		return ck, nil, nil, err
	}
	p = NewParams(ck.Config)
	if err := binary.Read(r, binary.LittleEndian, p.All); err != nil {
		return ck, nil, nil, fmt.Errorf("model: reading params: %w", err)
	}
	if ck.HasOpt {
		opt = NewAdamW(p)
		var step int64
		binary.Read(r, binary.LittleEndian, &step)
		opt.Step = int(step)
		binary.Read(r, binary.LittleEndian, opt.M)
		if err := binary.Read(r, binary.LittleEndian, opt.V); err != nil {
			return ck, p, nil, fmt.Errorf("model: reading optimizer state: %w", err)
		}
	}
	return ck, p, opt, nil
}
