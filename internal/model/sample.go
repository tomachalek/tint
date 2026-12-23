package model

import (
	"math"
	"math/rand/v2"
	"sort"
)

// SampleOpts controls token sampling.
type SampleOpts struct {
	Temperature float32 // <= 0 means greedy
	TopK        int     // 0 = no limit
	TopP        float32 // 0 = no nucleus filtering
	// RepeatPenalty > 1 divides the logits of tokens seen in the last
	// RepeatWindow positions (common trick against loops in tiny models).
	RepeatPenalty float32
	RepeatWindow  int
	// NoRepeatNgram > 0 forbids repeating any N-token sequence of the
	// history: a token that would complete an N-gram already present is
	// never chosen. It breaks loops like "ó stroji, ó stroji, ..." but also
	// refrains, so 0 (off) is the default; 3-4 suit poetry.
	NoRepeatNgram int
}

// DefaultSampleOpts are reasonable settings for a tiny model.
func DefaultSampleOpts() SampleOpts {
	return SampleOpts{Temperature: 0.8, TopK: 40, RepeatPenalty: 1.1, RepeatWindow: 32}
}

// Candidate is a token with its probability.
type Candidate struct {
	ID   int32
	Prob float32
}

// TopK returns the k most likely tokens of a probability row.
func TopK(probs []float32, k int) []Candidate {
	cs := make([]Candidate, 0, k+1)
	for i, p := range probs {
		if len(cs) < k || p > cs[len(cs)-1].Prob {
			cs = append(cs, Candidate{int32(i), p})
			sort.Slice(cs, func(a, b int) bool { return cs[a].Prob > cs[b].Prob })
			if len(cs) > k {
				cs = cs[:k]
			}
		}
	}
	return cs
}

// Sample draws a token from a probability row (temperature 1 probabilities
// as produced by Forward) according to opts. history is used for the
// repetition penalty. It returns the chosen id and its probability under
// the adjusted distribution.
func Sample(probs []float32, history []int32, opts SampleOpts, rng *rand.Rand) (int32, float32) {
	V := len(probs)
	logits := make([]float64, V)
	for i, p := range probs {
		logits[i] = math.Log(math.Max(float64(p), 1e-30))
	}
	if opts.RepeatPenalty > 1 && opts.RepeatWindow > 0 {
		lo := max(0, len(history)-opts.RepeatWindow)
		seen := map[int32]bool{}
		for _, id := range history[lo:] {
			if !seen[id] {
				seen[id] = true
				logits[id] -= math.Log(float64(opts.RepeatPenalty))
			}
		}
	}
	banNgramRepeats(logits, history, opts.NoRepeatNgram)
	if opts.Temperature <= 0 {
		best := 0
		for i := range logits {
			if logits[i] > logits[best] {
				best = i
			}
		}
		return int32(best), 1
	}
	if opts.TopK <= 0 && (opts.TopP <= 0 || opts.TopP >= 1) {
		// plain temperature sampling (e.g. RL rollouts): no sorting needed
		mx := logits[0]
		for _, l := range logits {
			mx = max(mx, l)
		}
		ps := make([]float64, V)
		var sum float64
		for i, l := range logits {
			ps[i] = math.Exp((l - mx) / float64(opts.Temperature))
			sum += ps[i]
		}
		u := rng.Float64() * sum
		for i, p := range ps {
			u -= p
			if u <= 0 {
				return int32(i), float32(p / sum)
			}
		}
		return int32(V - 1), float32(ps[V-1] / sum)
	}
	idx := make([]int, V)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
	if opts.TopK > 0 && opts.TopK < V {
		idx = idx[:opts.TopK]
	}
	mx := logits[idx[0]]
	ps := make([]float64, len(idx))
	var sum float64
	for i, id := range idx {
		ps[i] = math.Exp((logits[id] - mx) / float64(opts.Temperature))
		sum += ps[i]
	}
	if opts.TopP > 0 && opts.TopP < 1 {
		var c float64
		for i := range ps {
			c += ps[i] / sum
			if c >= float64(opts.TopP) {
				idx, ps = idx[:i+1], ps[:i+1]
				break
			}
		}
		sum = 0
		for _, p := range ps {
			sum += p
		}
	}
	u := rng.Float64() * sum
	for i, p := range ps {
		u -= p
		if u <= 0 {
			return int32(idx[i]), float32(p / sum)
		}
	}
	return int32(idx[len(idx)-1]), float32(ps[len(ps)-1] / sum)
}

// banNgramRepeats sets the logits of tokens that would repeat an n-gram of
// history to -Inf (unless that would ban every token).
func banNgramRepeats(logits []float64, history []int32, n int) {
	if n <= 0 || len(history) < n {
		return
	}
	k := n - 1 // length of the prefix that must match
	tail := history[len(history)-k:]
	var banned []int32
	for i := 0; i+k < len(history); i++ {
		match := true
		for j := 0; j < k; j++ {
			if history[i+j] != tail[j] {
				match = false
				break
			}
		}
		if match {
			banned = append(banned, history[i+k])
		}
	}
	if len(banned) == 0 {
		return
	}
	saved := make([]float64, len(banned))
	alive := false
	for i, id := range banned {
		saved[i] = logits[id]
		logits[id] = math.Inf(-1)
	}
	for _, l := range logits {
		if !math.IsInf(l, -1) {
			alive = true
			break
		}
	}
	if !alive {
		for i, id := range banned {
			logits[id] = saved[i]
		}
	}
}

// Step runs the model on the last Ctx tokens of ctx and returns the next
// token distribution (a view into Acts.Probs, valid until the next call).
func (m *Model) Step(ctx []int32) []float32 {
	if len(ctx) > m.Cfg.Ctx {
		ctx = ctx[len(ctx)-m.Cfg.Ctx:]
	}
	T := len(ctx)
	m.Forward(ctx, 1, T)
	V := m.Cfg.Vocab
	return m.Acts.Probs[(T-1)*V : T*V]
}

// Generate appends n sampled tokens to prompt. If fn is non-nil it is called
// after every token with the chosen id and the distribution it was drawn
// from; returning false stops generation. stop (if >= 0) ends generation
// when produced.
func (m *Model) Generate(prompt []int32, n int, opts SampleOpts, rng *rand.Rand, stop int32, fn func(id int32, probs []float32) bool) []int32 {
	out := append([]int32(nil), prompt...)
	for i := 0; i < n; i++ {
		probs := m.Step(out)
		id, _ := Sample(probs, out, opts, rng)
		out = append(out, id)
		if fn != nil && !fn(id, probs) {
			break
		}
		if id == stop {
			break
		}
	}
	return out
}
