// Package bpe implements a byte-level byte-pair-encoding tokenizer.
//
// Token ids 0..255 are raw bytes, followed by one id per learned merge, then
// the special tokens (e.g. "<|doc|>"). Text is first split into pre-tokens
// (words with their leading space, digit runs, single punctuation marks,
// newlines) and merges never cross pre-token boundaries.
package bpe

import (
	"container/heap"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// DocToken marks the beginning of a document.
const DocToken = "<|doc|>"

// Tokenizer is a trained BPE model.
type Tokenizer struct {
	Merges   [][2]int32 `json:"merges"`
	Specials []string   `json:"specials"`

	ranks  map[uint64]int32 // pair -> merge index
	vocab  [][]byte         // id -> bytes
	mu     sync.RWMutex
	cache  map[string][]int32
	specID map[string]int32
}

func pairKey(a, b int32) uint64 { return uint64(uint32(a))<<32 | uint64(uint32(b)) }

func (t *Tokenizer) init() {
	t.ranks = make(map[uint64]int32, len(t.Merges))
	t.vocab = make([][]byte, 256, 256+len(t.Merges)+len(t.Specials))
	for i := 0; i < 256; i++ {
		t.vocab[i] = []byte{byte(i)}
	}
	for i, m := range t.Merges {
		t.ranks[pairKey(m[0], m[1])] = int32(i)
		v := append(append([]byte{}, t.vocab[m[0]]...), t.vocab[m[1]]...)
		t.vocab = append(t.vocab, v)
	}
	t.specID = map[string]int32{}
	for _, s := range t.Specials {
		t.specID[s] = int32(len(t.vocab))
		t.vocab = append(t.vocab, []byte(s))
	}
	t.cache = map[string][]int32{}
}

// VocabSize is the number of token ids.
func (t *Tokenizer) VocabSize() int { return len(t.vocab) }

// Special returns the id of a special token, or -1.
func (t *Tokenizer) Special(s string) int32 {
	if id, ok := t.specID[s]; ok {
		return id
	}
	return -1
}

// IsSpecial reports whether id is a special token.
func (t *Tokenizer) IsSpecial(id int32) bool { return int(id) >= 256+len(t.Merges) }

// TokenBytes returns the raw bytes of a token.
func (t *Tokenizer) TokenBytes(id int32) []byte { return t.vocab[id] }

// TokenString returns a printable representation of a single token.
// Incomplete UTF-8 sequences are shown as hex bytes.
func (t *Tokenizer) TokenString(id int32) string {
	if id < 0 || int(id) >= len(t.vocab) {
		return "�"
	}
	b := t.vocab[id]
	if utf8.Valid(b) {
		return string(b)
	}
	var sb strings.Builder
	for len(b) > 0 {
		r, n := utf8.DecodeRune(b)
		if r == utf8.RuneError && n <= 1 {
			fmt.Fprintf(&sb, "<%02X>", b[0])
			b = b[1:]
			continue
		}
		sb.WriteRune(r)
		b = b[n:]
	}
	return sb.String()
}

// Decode converts ids back to text.
func (t *Tokenizer) Decode(ids []int32) string {
	var buf []byte
	for _, id := range ids {
		if id >= 0 && int(id) < len(t.vocab) {
			buf = append(buf, t.vocab[id]...)
		}
	}
	return strings.ToValidUTF8(string(buf), "�")
}

// Hash identifies the tokenizer (stored in model checkpoints).
func (t *Tokenizer) Hash() string {
	b, _ := json.Marshal(t)
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:8])
}

// Save writes the tokenizer as JSON.
func (t *Tokenizer) Save(path string) error {
	b, err := json.Marshal(t)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// Load reads a tokenizer written by Save.
func Load(path string) (*Tokenizer, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, err := Parse(b)
	if err != nil {
		return nil, fmt.Errorf("bpe: %s: %w", path, err)
	}
	return t, nil
}

// Parse reads a tokenizer from its JSON form (as written by Save).
func Parse(b []byte) (*Tokenizer, error) {
	t := &Tokenizer{}
	if err := json.Unmarshal(b, t); err != nil {
		return nil, err
	}
	t.init()
	return t, nil
}

// Normalize applies the text normalisation used before tokenisation (NFC).
func Normalize(s string) string { return norm.NFC.String(s) }

type runeClass int

const (
	clsLetter runeClass = iota
	clsDigit
	clsSpace
	clsNewline
	clsOther
)

func classify(r rune) runeClass {
	switch {
	case r == '\n':
		return clsNewline
	case unicode.IsLetter(r) || unicode.IsMark(r):
		return clsLetter
	case unicode.IsDigit(r):
		return clsDigit
	case unicode.IsSpace(r):
		return clsSpace
	}
	return clsOther
}

// PreTokenize splits text into pre-tokens. A single space is attached to the
// following word; digit runs are capped at 3 digits; punctuation marks are
// separate pre-tokens.
func PreTokenize(s string, fn func(string)) {
	i := 0
	for i < len(s) {
		start := i
		r, n := utf8.DecodeRuneInString(s[i:])
		c := classify(r)
		if c == clsSpace && r == ' ' && i+n < len(s) {
			r2, _ := utf8.DecodeRuneInString(s[i+n:])
			if c2 := classify(r2); c2 == clsLetter || c2 == clsDigit || c2 == clsOther {
				i += n
				r, n, c = r2, utf8.RuneLen(r2), c2
			}
		}
		i += n
		switch c {
		case clsLetter:
			for i < len(s) {
				r, n := utf8.DecodeRuneInString(s[i:])
				if classify(r) != clsLetter {
					break
				}
				i += n
			}
		case clsDigit:
			for k := 1; k < 3 && i < len(s); k++ {
				r, n := utf8.DecodeRuneInString(s[i:])
				if classify(r) != clsDigit {
					break
				}
				i += n
			}
		case clsSpace, clsNewline:
			for i < len(s) {
				r2, n := utf8.DecodeRuneInString(s[i:])
				if classify(r2) != c {
					break
				}
				// leave one space to attach to the next word
				if c == clsSpace && r2 == ' ' && i+n < len(s) {
					r3, _ := utf8.DecodeRuneInString(s[i+n:])
					if c3 := classify(r3); c3 != clsSpace && c3 != clsNewline {
						break
					}
				}
				i += n
			}
		}
		_ = r
		fn(s[start:i])
	}
}

// Encode converts text to token ids. Special tokens occurring literally in
// the text are recognised.
func (t *Tokenizer) Encode(s string) []int32 {
	var out []int32
	for s != "" {
		pos, which := -1, ""
		for _, sp := range t.Specials {
			if p := strings.Index(s, sp); p >= 0 && (pos < 0 || p < pos) {
				pos, which = p, sp
			}
		}
		chunk := s
		if pos >= 0 {
			chunk = s[:pos]
		}
		PreTokenize(Normalize(chunk), func(w string) { out = append(out, t.encodeWord(w)...) })
		if pos < 0 {
			break
		}
		out = append(out, t.specID[which])
		s = s[pos+len(which):]
	}
	return out
}

func (t *Tokenizer) encodeWord(w string) []int32 {
	t.mu.RLock()
	ids, ok := t.cache[w]
	t.mu.RUnlock()
	if ok {
		return ids
	}
	ids = make([]int32, len(w))
	for i := 0; i < len(w); i++ {
		ids[i] = int32(w[i])
	}
	for len(ids) > 1 {
		best, bi := int32(-1), -1
		for i := 0; i+1 < len(ids); i++ {
			if r, ok := t.ranks[pairKey(ids[i], ids[i+1])]; ok && (best < 0 || r < best) {
				best, bi = r, i
			}
		}
		if bi < 0 {
			break
		}
		ids[bi] = 256 + best
		ids = append(ids[:bi+1], ids[bi+2:]...)
	}
	t.mu.Lock()
	if len(t.cache) > 1<<20 {
		t.cache = map[string][]int32{}
	}
	t.cache[w] = ids
	t.mu.Unlock()
	return ids
}

// Counter accumulates pre-token frequencies for training.
type Counter map[string]int64

// Add pre-tokenizes text and counts the pieces.
func (c Counter) Add(text string) {
	PreTokenize(Normalize(text), func(w string) { c[w]++ })
}

type word struct {
	syms  []int32
	count int64
}

type pairItem struct {
	key   uint64
	count int64
}

type pairHeap []pairItem

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	if h[i].count != h[j].count {
		return h[i].count > h[j].count
	}
	return h[i].key < h[j].key // deterministic tie-break
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x any)   { *h = append(*h, x.(pairItem)) }
func (h *pairHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

// Train learns merges until the vocabulary (bytes + merges + specials)
// reaches vocabSize. Pre-tokens seen fewer than minCount times are ignored.
// progress, if non-nil, is called periodically with the number of merges.
func Train(counts Counter, vocabSize int, specials []string, minCount int64, progress func(done, total int)) *Tokenizer {
	nMerges := vocabSize - 256 - len(specials)
	if nMerges < 0 {
		nMerges = 0
	}
	keys := make([]string, 0, len(counts))
	for w, c := range counts {
		if c >= minCount {
			keys = append(keys, w)
		}
	}
	sort.Strings(keys)
	words := make([]word, len(keys))
	pairCount := map[uint64]int64{}
	where := map[uint64][]int32{} // may contain duplicates / stale entries
	for wi, w := range keys {
		syms := make([]int32, len(w))
		for i := 0; i < len(w); i++ {
			syms[i] = int32(w[i])
		}
		words[wi] = word{syms, counts[w]}
		for i := 0; i+1 < len(syms); i++ {
			k := pairKey(syms[i], syms[i+1])
			pairCount[k] += counts[w]
			where[k] = append(where[k], int32(wi))
		}
	}
	h := make(pairHeap, 0, len(pairCount))
	for k, c := range pairCount {
		h = append(h, pairItem{k, c})
	}
	heap.Init(&h)

	tok := &Tokenizer{Specials: specials}
	for len(tok.Merges) < nMerges && h.Len() > 0 {
		it := heap.Pop(&h).(pairItem)
		cur := pairCount[it.key]
		if cur != it.count {
			if cur > 0 {
				heap.Push(&h, pairItem{it.key, cur})
			}
			continue
		}
		if cur <= 0 {
			break
		}
		a, b := int32(it.key>>32), int32(uint32(it.key))
		z := int32(256 + len(tok.Merges))
		tok.Merges = append(tok.Merges, [2]int32{a, b})
		touched := map[uint64]bool{}
		seen := map[int32]bool{}
		for _, wi := range where[it.key] {
			if seen[wi] {
				continue
			}
			seen[wi] = true
			w := &words[wi]
			s := w.syms
			out := s[:0:0]
			for i := 0; i < len(s); i++ {
				if i+1 < len(s) && s[i] == a && s[i+1] == b {
					if len(out) > 0 {
						prev := out[len(out)-1]
						// If prev was merged in this pass, (b,a) was
						// already discounted when handling that merge.
						if prev != z {
							pairCount[pairKey(prev, a)] -= w.count
							touched[pairKey(prev, a)] = true
						}
						k := pairKey(prev, z)
						pairCount[k] += w.count
						where[k] = append(where[k], wi)
						touched[k] = true
					}
					if i+2 < len(s) {
						next := s[i+2]
						// If next starts another (a,b) match it will be
						// merged too; account for it as (z,z) below.
						pairCount[pairKey(b, next)] -= w.count
						touched[pairKey(b, next)] = true
						if !(next == a && i+3 < len(s) && s[i+3] == b) {
							k := pairKey(z, next)
							pairCount[k] += w.count
							where[k] = append(where[k], wi)
							touched[k] = true
						}
					}
					out = append(out, z)
					i++
					continue
				}
				out = append(out, s[i])
			}
			w.syms = out
		}
		delete(pairCount, it.key)
		delete(where, it.key)
		for k := range touched {
			if c := pairCount[k]; c > 0 {
				heap.Push(&h, pairItem{k, c})
			}
		}
		if progress != nil && len(tok.Merges)%100 == 0 {
			progress(len(tok.Merges), nMerges)
		}
	}
	tok.init()
	return tok
}
