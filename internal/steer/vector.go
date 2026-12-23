// Package steer contains the mechanisms for nudging a trained model towards
// a topic or mood:
//
//   - activation steering vectors (difference of mean residual activations
//     between two sets of texts, added at inference time),
//   - a primitive RL loop (REINFORCE with a KL penalty against a frozen
//     reference model) driven by a lexicon reward or human feedback.
package steer

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"unicode"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
)

// Vector is an activation steering vector for one layer.
type Vector struct {
	Name  string    `json:"name"`
	Layer int       `json:"layer"` // added to the residual after this block
	Vec   []float32 `json:"vec"`
	// ResidNorm is the mean L2 norm of the residual stream at this layer
	// (useful to judge how strong alpha*Vec is).
	ResidNorm float32 `json:"resid_norm"`
	SetA      string  `json:"set_a"`
	SetB      string  `json:"set_b"`
}

// Save writes the vector as JSON.
func (v *Vector) Save(path string) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// LoadVector reads a vector written by Save.
func LoadVector(path string) (*Vector, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	v := &Vector{}
	return v, json.Unmarshal(b, v)
}

// Norm returns the L2 norm of the vector.
func (v *Vector) Norm() float32 {
	var s float64
	for _, x := range v.Vec {
		s += float64(x) * float64(x)
	}
	return float32(math.Sqrt(s))
}

// SetSpec selects texts for one side of a steering vector. Exactly one of
// the fields should be set; an empty spec means "random training text".
type SetSpec struct {
	Filter string   // document attribute filter, e.g. "genre=auto"
	Words  []string // lemmas or word forms; windows around their occurrences
	Texts  []string // literal texts
}

func (s SetSpec) String() string {
	switch {
	case s.Filter != "":
		return "filter:" + s.Filter
	case len(s.Words) > 0:
		return "words:" + strings.Join(s.Words, ",")
	case len(s.Texts) > 0:
		return fmt.Sprintf("%d texts", len(s.Texts))
	}
	return "random"
}

// ParseSetSpec parses "filter:genre=auto", "words:auto,motor", "file:x.txt"
// (one text per line) or "" / "random".
func ParseSetSpec(s string) (SetSpec, error) {
	kind, val, _ := strings.Cut(s, ":")
	switch kind {
	case "", "random":
		return SetSpec{}, nil
	case "filter":
		return SetSpec{Filter: val}, nil
	case "words":
		return SetSpec{Words: splitList(val)}, nil
	case "file":
		b, err := os.ReadFile(val)
		if err != nil {
			return SetSpec{}, err
		}
		var texts []string
		for _, l := range strings.Split(string(b), "\n") {
			if l = strings.TrimSpace(l); l != "" {
				texts = append(texts, l)
			}
		}
		return SetSpec{Texts: texts}, nil
	}
	return SetSpec{}, fmt.Errorf("steer: unknown set spec %q (use filter:, words:, file: or random)", s)
}

func splitList(s string) []string {
	var out []string
	for _, w := range strings.FieldsFunc(s, func(r rune) bool { return r == ',' || unicode.IsSpace(r) }) {
		out = append(out, w)
	}
	return out
}

// Corpus bundles what the steering code needs from a data directory.
type Corpus struct {
	Tok   *bpe.Tokenizer
	Train []uint16
	Docs  []data.DocEntry
	Forms data.Forms
}

// LoadCorpus loads tokens, doc index and forms (missing forms are fine).
func LoadCorpus(dir string, tok *bpe.Tokenizer) (*Corpus, error) {
	toks, err := data.ReadTokens(dir + "/" + data.TrainFile)
	if err != nil {
		return nil, err
	}
	docs, err := data.ReadDocs(dir)
	if err != nil {
		return nil, err
	}
	forms, _ := data.ReadForms(dir)
	return &Corpus{Tok: tok, Train: toks, Docs: docs, Forms: forms}, nil
}

// ExpandWords maps lemmas to their word forms (plus the word itself and a
// capitalised variant).
func (c *Corpus) ExpandWords(words []string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(w string) {
		if w != "" && !seen[w] {
			seen[w] = true
			out = append(out, w)
		}
	}
	for _, w := range words {
		w = bpe.Normalize(w)
		add(w)
		for _, f := range c.Forms[strings.ToLower(w)] {
			add(f)
		}
	}
	n := len(out)
	for _, w := range out[:n] {
		r := []rune(w)
		r[0] = unicode.ToUpper(r[0])
		add(string(r))
	}
	return out
}

// windows returns up to n token windows (length T) for a set spec.
func (c *Corpus) windows(s SetSpec, n, T int, rng *rand.Rand) ([][]int32, error) {
	var out [][]int32
	take := func(off int) {
		off = max(0, min(off, len(c.Train)-T))
		w := make([]int32, T)
		for i := range w {
			w[i] = int32(c.Train[off+i])
		}
		out = append(out, w)
	}
	switch {
	case len(s.Texts) > 0:
		for i := 0; i < n && i < len(s.Texts)*4; i++ {
			ids := append([]int32{c.Tok.Special(bpe.DocToken)}, c.Tok.Encode(s.Texts[i%len(s.Texts)])...)
			if len(ids) > T {
				ids = ids[:T]
			}
			out = append(out, ids)
		}
	case s.Filter != "":
		f, err := data.ParseFilter(s.Filter)
		if err != nil {
			return nil, err
		}
		spans := data.Spans(c.Docs, "train", f)
		if len(spans) == 0 {
			return nil, fmt.Errorf("steer: filter %q matches no documents", s.Filter)
		}
		for i := 0; i < n; i++ {
			sp := spans[rng.IntN(len(spans))]
			take(sp.Off + rng.IntN(max(1, sp.Len-T)))
		}
	case len(s.Words) > 0:
		// find occurrences of the encoded word forms (with leading space)
		byFirst := map[uint16][][]int32{}
		for _, w := range c.ExpandWords(s.Words) {
			p := c.Tok.Encode(" " + w)
			byFirst[uint16(p[0])] = append(byFirst[uint16(p[0])], p)
		}
		var hits []int
		for i := 0; i < len(c.Train) && len(hits) < 100*n; i++ {
			for _, p := range byFirst[c.Train[i]] {
				if matchAt(c.Train, i, p) {
					hits = append(hits, i+len(p))
					break
				}
			}
		}
		if len(hits) == 0 {
			return nil, fmt.Errorf("steer: none of the words %v occur in the training data", s.Words)
		}
		for i := 0; i < n; i++ {
			// window ending a few tokens after the occurrence
			take(hits[rng.IntN(len(hits))] - T + 4)
		}
	default:
		for i := 0; i < n; i++ {
			take(rng.IntN(len(c.Train) - T))
		}
	}
	return out, nil
}

func matchAt(toks []uint16, i int, p []int32) bool {
	if i+len(p) > len(toks) {
		return false
	}
	for j, v := range p {
		if int32(toks[i+j]) != v {
			return false
		}
	}
	return true
}

// meanResidual averages the residual stream after block layer over all
// positions of all windows. It also returns the mean residual norm.
func meanResidual(m *model.Model, wins [][]int32, layer int) ([]float64, float64) {
	C := m.Cfg.Dim
	sum := make([]float64, C)
	var normSum float64
	cnt := 0
	for _, w := range wins {
		m.Forward(w, 1, len(w))
		res := m.Acts.Residual(layer + 1)
		for t := 0; t < len(w); t++ {
			var n2 float64
			for i := 0; i < C; i++ {
				v := float64(res[t*C+i])
				sum[i] += v
				n2 += v * v
			}
			normSum += math.Sqrt(n2)
			cnt++
		}
	}
	for i := range sum {
		sum[i] /= float64(cnt)
	}
	return sum, normSum / float64(cnt)
}

// Compute builds a steering vector mean(A) - mean(B) at the given layer
// from n windows per set.
func Compute(m *model.Model, c *Corpus, a, b SetSpec, layer, n int, seed uint64) (*Vector, error) {
	if layer < 0 || layer >= m.Cfg.Layers {
		return nil, fmt.Errorf("steer: layer %d out of range [0,%d)", layer, m.Cfg.Layers)
	}
	saved := m.Steer
	m.Steer = nil
	defer func() { m.Steer = saved }()
	rng := rand.New(rand.NewPCG(seed, 3))
	T := m.Cfg.Ctx
	wa, err := c.windows(a, n, T, rng)
	if err != nil {
		return nil, err
	}
	wb, err := c.windows(b, n, T, rng)
	if err != nil {
		return nil, err
	}
	ma, na := meanResidual(m, wa, layer)
	mb, nb := meanResidual(m, wb, layer)
	v := &Vector{Name: a.String(), Layer: layer, Vec: make([]float32, len(ma)),
		ResidNorm: float32((na + nb) / 2), SetA: a.String(), SetB: b.String()}
	for i := range ma {
		v.Vec[i] = float32(ma[i] - mb[i])
	}
	return v, nil
}
