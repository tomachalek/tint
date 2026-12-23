package steer

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"sync"
	"unicode"

	"tint/internal/bpe"
	"tint/internal/model"
)

// RLOptions configures the RL loop.
type RLOptions struct {
	Batch     int      // rollouts per update
	GenLen    int      // generated tokens per rollout
	PromptLen int      // prompt tokens taken from the start of random documents
	Prompts   []string // fixed prompts instead of corpus document starts
	LR        float32
	Beta      float32 // KL penalty coefficient
	Temp      float32 // sampling temperature for rollouts (1 = on-policy)
	Seed      uint64
}

// Defaults fills unset fields.
func (o *RLOptions) Defaults() {
	if o.Batch == 0 {
		o.Batch = 16
	}
	if o.GenLen == 0 {
		o.GenLen = 32
	}
	if o.PromptLen == 0 {
		o.PromptLen = 4
	}
	if o.LR == 0 {
		o.LR = 5e-5
	}
	if o.Beta == 0 {
		o.Beta = 0.05
	}
	if o.Temp == 0 {
		o.Temp = 1
	}
	if o.Seed == 0 {
		o.Seed = 77
	}
}

// Rollout is one sampled continuation.
type Rollout struct {
	Tokens    []int32 // prompt + generation
	PromptLen int
	Text      string // decoded generation (without prompt)
	Prompt    string
	LogP      []float32 // policy log-prob of each generated token
	LogPRef   []float32 // reference log-prob of each generated token
	// GenEnd is the number of generated tokens that count: generation goes
	// on after a document boundary (to keep the batch rectangular), but
	// those tokens are ignored for reward, KL and the gradient.
	GenEnd int
}

// KL is the sample estimate sum(logp - logp_ref) over generated tokens.
func (r *Rollout) KL() float32 {
	var s float32
	for i := range r.LogP[:r.GenEnd] {
		s += r.LogP[i] - r.LogPRef[i]
	}
	return s
}

// RLStats summarises one update.
type RLStats struct {
	Step       int
	MeanReward float32 // task reward (without KL)
	MeanKL     float32
	Objective  float32 // reward - beta*KL
	GradNorm   float32
	Best       string
	Worst      string
}

// RL fine-tunes Policy with REINFORCE. The reward of a rollout is
// task_reward - Beta*KL(policy || reference); the advantage is the reward
// minus the batch mean, divided by the batch standard deviation.
type RL struct {
	Opts   RLOptions
	Tok    *bpe.Tokenizer
	Policy *model.Model
	Ref    *model.Model
	Opt    *model.AdamW
	Corpus *Corpus
	Step   int

	mu  sync.Mutex // guards Policy.P and Opt during updates and syncs
	rng *rand.Rand
	eng rlEngine
}

// rlEngine runs the model computations of RL on the CPU or the GPU.
// Policy.P and Opt are the host copies; a GPU engine writes its state back
// in sync. Callers hold r.mu.
type rlEngine interface {
	// lastProbs runs policy and reference on x ([B*L] tokens) and writes
	// the next-token distributions after each sequence's last position
	// into pol and ref ([B*V] each).
	lastProbs(x []int32, B, L int, pol, ref []float32) error
	// update does a weighted policy-gradient step and returns the grad norm.
	update(x, y []int32, w []float32, B, L int, lr, clip float32) (float32, error)
	sync() error
	close()
	describe() string
}

// cpuRL runs everything on the CPU models.
type cpuRL struct {
	r   *RL
	gen *model.Model // policy view with its own buffers for generation
}

func (e *cpuRL) lastProbs(x []int32, B, L int, pol, ref []float32) error {
	V := e.r.Policy.Cfg.Vocab
	for _, mv := range []struct {
		m   *model.Model
		dst []float32
	}{{e.gen, pol}, {e.r.Ref, ref}} {
		mv.m.Forward(x, B, L)
		for i := 0; i < B; i++ {
			copy(mv.dst[i*V:(i+1)*V], mv.m.Acts.Probs[(i*L+L-1)*V:(i*L+L)*V])
		}
	}
	return nil
}

func (e *cpuRL) update(x, y []int32, w []float32, B, L int, lr, clip float32) (float32, error) {
	m := e.r.Policy
	m.Forward(x, B, L)
	m.ZeroGrad()
	m.Backward(y, w)
	return e.r.Opt.Update(m.G, lr, clip), nil
}

func (e *cpuRL) sync() error      { return nil }
func (e *cpuRL) close()           {}
func (e *cpuRL) describe() string { return "CPU" }

// NewRL creates an RL trainer; the reference model is a frozen copy of
// policy. corpus may be nil if Prompts are given.
func NewRL(policy *model.Model, tok *bpe.Tokenizer, corpus *Corpus, o RLOptions) (*RL, error) {
	o.Defaults()
	if (corpus == nil || len(corpus.Docs) == 0) && len(o.Prompts) == 0 {
		return nil, fmt.Errorf("steer: RL needs a corpus or prompts")
	}
	r := &RL{Opts: o, Tok: tok, Policy: policy, Ref: policy.Clone(), Corpus: corpus,
		rng: rand.New(rand.NewPCG(o.Seed, 5))}
	r.Opt = model.NewAdamW(policy.P)
	r.Opt.WeightDecay = 0
	r.eng = &cpuRL{r: r, gen: model.FromParams(policy.Cfg, policy.P)}
	return r, nil
}

// UseGPU moves policy, reference and optimizer to the GPU (binary built
// with "make cuda"). The batch size must not change afterwards.
func (r *RL) UseGPU(tf32 bool) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.eng.sync(); err != nil {
		return err
	}
	e, err := newGPURL(r, tf32)
	if err != nil {
		return err
	}
	r.eng.close()
	r.eng = e
	return nil
}

// Device describes where RL runs.
func (r *RL) Device() string { return r.eng.describe() }

// Sync copies the current policy weights (and optimizer state) into
// Policy.P / Opt. Needed before saving Policy when running on the GPU.
func (r *RL) Sync() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.eng.sync()
}

// Close releases GPU resources (no-op on the CPU).
func (r *RL) Close() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.eng.close()
}

// Snapshot returns a copy of the current policy weights.
func (r *RL) Snapshot() *model.Model {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.eng.sync() // on failure the snapshot is merely older
	return r.Policy.Clone()
}

func (r *RL) prompt() []int32 {
	doc := r.Tok.Special(bpe.DocToken)
	if len(r.Opts.Prompts) > 0 {
		p := r.Opts.Prompts[r.rng.IntN(len(r.Opts.Prompts))]
		return append([]int32{doc}, r.Tok.Encode(p)...)
	}
	c := r.Corpus
	for tries := 0; tries < 100; tries++ {
		d := c.Docs[r.rng.IntN(len(c.Docs))]
		if d.Split != "train" || d.Len < r.Opts.PromptLen+1 {
			continue
		}
		ids := make([]int32, r.Opts.PromptLen)
		for i := range ids {
			ids[i] = int32(c.Train[d.Off+i])
		}
		return ids
	}
	return []int32{doc}
}

func logSoftmaxAt(probs []float32, id int32) float32 {
	return float32(math.Log(math.Max(float64(probs[id]), 1e-30)))
}

// Rollouts samples Batch continuations of one prompt (shared so that all
// sequences in the batch have equal length).
func (r *RL) Rollouts() ([]*Rollout, error) {
	o := r.Opts
	prompt := r.prompt()
	T := r.Policy.Cfg.Ctx
	if len(prompt)+o.GenLen > T {
		prompt = prompt[max(0, len(prompt)+o.GenLen-T):]
	}
	B := o.Batch
	V := r.Policy.Cfg.Vocab
	seqs := make([][]int32, B)
	for i := range seqs {
		seqs[i] = append([]int32(nil), prompt...)
	}
	outs := make([]*Rollout, B)
	for i := range outs {
		outs[i] = &Rollout{PromptLen: len(prompt), Prompt: r.Tok.Decode(dropDoc(r.Tok, prompt))}
	}
	so := model.SampleOpts{Temperature: o.Temp}
	doc := r.Tok.Special(bpe.DocToken)
	ended := make([]bool, B)
	for i := range outs {
		outs[i].GenEnd = o.GenLen
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	pol, ref := make([]float32, B*V), make([]float32, B*V)
	for step := 0; step < o.GenLen; step++ {
		L := len(seqs[0])
		x := make([]int32, 0, B*L)
		for _, s := range seqs {
			x = append(x, s...)
		}
		if err := r.eng.lastProbs(x, B, L, pol, ref); err != nil {
			return nil, err
		}
		for i := range seqs {
			row := pol[i*V : (i+1)*V]
			id, _ := model.Sample(row, nil, so, r.rng)
			outs[i].LogP = append(outs[i].LogP, logSoftmaxAt(row, id))
			outs[i].LogPRef = append(outs[i].LogPRef, logSoftmaxAt(ref[i*V:(i+1)*V], id))
			seqs[i] = append(seqs[i], id)
			if id == doc && !ended[i] {
				ended[i] = true
				outs[i].GenEnd = step
			}
		}
	}
	for i, s := range seqs {
		outs[i].Tokens = s
		outs[i].Text = r.Tok.Decode(s[len(prompt) : len(prompt)+outs[i].GenEnd])
	}
	return outs, nil
}

func dropDoc(tok *bpe.Tokenizer, ids []int32) []int32 {
	var out []int32
	for _, id := range ids {
		if !tok.IsSpecial(id) {
			out = append(out, id)
		}
	}
	return out
}

// Update performs one policy-gradient step given task rewards for the
// rollouts (as returned by Rollouts).
func (r *RL) Update(rolls []*Rollout, rewards []float32) (RLStats, error) {
	o := r.Opts
	B := len(rolls)
	L := len(rolls[0].Tokens) - 1
	st := RLStats{Step: r.Step + 1}
	obj := make([]float64, B)
	var mean float64
	for i, ro := range rolls {
		kl := ro.KL()
		st.MeanReward += rewards[i] / float32(B)
		st.MeanKL += kl / float32(B)
		obj[i] = float64(rewards[i] - o.Beta*kl)
		mean += obj[i] / float64(B)
	}
	var vr float64
	for _, v := range obj {
		vr += (v - mean) * (v - mean) / float64(B)
	}
	std := math.Sqrt(vr) + 1e-6
	st.Objective = float32(mean)
	best, worst := 0, 0
	for i := range rewards {
		if rewards[i] > rewards[best] {
			best = i
		}
		if rewards[i] < rewards[worst] {
			worst = i
		}
	}
	st.Best, st.Worst = rolls[best].Text, rolls[worst].Text

	// Loss = sum_i A_i * sum_t CE(token_t) / (B*G); minimising it raises
	// the log-probability of above-average rollouts.
	x := make([]int32, B*L)
	y := make([]int32, B*L)
	w := make([]float32, B*L)
	G := o.GenLen
	for i, ro := range rolls {
		adv := float32((obj[i] - mean) / std)
		for t := 0; t < L; t++ {
			x[i*L+t] = ro.Tokens[t]
			if g := t + 1 - ro.PromptLen; g >= 0 && g < ro.GenEnd {
				y[i*L+t] = ro.Tokens[t+1]
				w[i*L+t] = adv / float32(B*G)
			} else {
				y[i*L+t] = -1
			}
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	gn, err := r.eng.update(x, y, w, B, L, o.LR, 1)
	if err != nil {
		return st, err
	}
	st.GradNorm = gn
	r.Step++
	return st, nil
}

// Lexicon is a word -> weight reward table. A key ending in "*" matches
// every word starting with the rest (e.g. "kyberneti*").
type Lexicon map[string]float32

// ParseLexicon reads entries like "auto 1, motor 1.5, smutný -1" or one
// entry per line ("word weight"); a missing weight means 1, lines starting
// with # are comments. Lemmas are expanded to all word forms through the
// corpus forms index (if c != nil); prefixes ("kyberneti*") are kept as is.
func ParseLexicon(s string, c *Corpus) (Lexicon, error) {
	lex := Lexicon{}
	var lines []string
	for _, ln := range strings.Split(s, "\n") {
		if !strings.HasPrefix(strings.TrimSpace(ln), "#") {
			lines = append(lines, ln)
		}
	}
	for _, entry := range strings.FieldsFunc(strings.Join(lines, "\n"), func(r rune) bool { return r == ',' || r == '\n' || r == ';' }) {
		f := strings.Fields(entry)
		if len(f) == 0 {
			continue
		}
		wgt := float32(1)
		if len(f) > 1 {
			v, err := strconv.ParseFloat(f[1], 32)
			if err != nil {
				return nil, fmt.Errorf("steer: bad lexicon weight in %q", entry)
			}
			wgt = float32(v)
		}
		words := []string{f[0]}
		if c != nil && !strings.HasSuffix(f[0], "*") {
			words = c.ExpandWords(words)
		}
		for _, w := range words {
			lex[strings.ToLower(w)] = wgt
		}
	}
	if len(lex) == 0 {
		return nil, fmt.Errorf("steer: empty lexicon")
	}
	return lex, nil
}

// LoadLexicon reads a lexicon file (see ParseLexicon).
func LoadLexicon(path string, c *Corpus) (Lexicon, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ParseLexicon(string(b), c)
}

// weight looks a lowercased word up, trying the prefix entries if needed.
func (l Lexicon) weight(w string) (float32, bool) {
	if wt, ok := l[w]; ok {
		return wt, true
	}
	for k, wt := range l {
		if p, ok := strings.CutSuffix(k, "*"); ok && p != "" && strings.HasPrefix(w, p) {
			return wt, true
		}
	}
	return 0, false
}

func lexWords(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) })
}

// Reward scores a text: the sum of weights of distinct lexicon words it
// contains (counting each word once discourages degenerate repetition).
func (l Lexicon) Reward(text string) float32 {
	seen := map[string]bool{}
	var r float32
	for _, w := range lexWords(text) {
		if wt, ok := l.weight(w); ok && !seen[w] {
			seen[w] = true
			r += wt
		}
	}
	return r
}

// Matches returns the lexicon words found in text (for highlighting).
func (l Lexicon) Matches(text string) map[string]float32 {
	out := map[string]float32{}
	for _, w := range lexWords(text) {
		if wt, ok := l.weight(w); ok {
			out[w] = wt
		}
	}
	return out
}
