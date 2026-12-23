// Package data handles the prepared training data: token shards (uint16
// little endian), the document index with structural attributes and the
// lemma -> word forms index.
package data

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// File names inside a data directory.
const (
	TokenizerFile = "tokenizer.json"
	TrainFile     = "train.bin"
	ValFile       = "val.bin"
	DocsFile      = "docs.jsonl"
	FormsFile     = "forms.tsv"
	MetaFile      = "meta.json"
)

// Meta describes a prepared data directory.
type Meta struct {
	Source      []string `json:"source"`
	VocabSize   int      `json:"vocab_size"`
	TrainTokens int      `json:"train_tokens"`
	ValTokens   int      `json:"val_tokens"`
	Docs        int      `json:"docs"`
	CorpusPos   int      `json:"corpus_positions"`
}

// DocEntry locates one document inside a token file.
type DocEntry struct {
	Split string            `json:"split"` // "train" or "val"
	Off   int               `json:"off"`
	Len   int               `json:"len"`
	Attrs map[string]string `json:"attrs,omitempty"`
}

// ReadTokens loads a uint16 token file.
func ReadTokens(path string) ([]uint16, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b)%2 != 0 {
		return nil, fmt.Errorf("data: %s: odd file size", path)
	}
	out := make([]uint16, len(b)/2)
	for i := range out {
		out[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return out, nil
}

// TokenWriter appends uint16 tokens to a file.
type TokenWriter struct {
	f   *os.File
	w   *bufio.Writer
	n   int
	buf [2]byte
}

// CreateTokens creates (truncates) a token file.
func CreateTokens(path string) (*TokenWriter, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	return &TokenWriter{f: f, w: bufio.NewWriterSize(f, 1<<20)}, nil
}

// Write appends tokens.
func (t *TokenWriter) Write(ids []int32) error {
	for _, id := range ids {
		if id < 0 || id > 0xffff {
			return fmt.Errorf("data: token id %d out of uint16 range", id)
		}
		binary.LittleEndian.PutUint16(t.buf[:], uint16(id))
		if _, err := t.w.Write(t.buf[:]); err != nil {
			return err
		}
	}
	t.n += len(ids)
	return nil
}

// Len is the number of tokens written so far.
func (t *TokenWriter) Len() int { return t.n }

// Close flushes and closes the file.
func (t *TokenWriter) Close() error {
	if err := t.w.Flush(); err != nil {
		t.f.Close()
		return err
	}
	return t.f.Close()
}

// ReadDocs loads the document index.
func ReadDocs(dir string) ([]DocEntry, error) {
	f, err := os.Open(filepath.Join(dir, DocsFile))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []DocEntry
	dec := json.NewDecoder(bufio.NewReader(f))
	for {
		var d DocEntry
		if err := dec.Decode(&d); err == io.EOF {
			return out, nil
		} else if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
}

// ReadMeta loads meta.json.
func ReadMeta(dir string) (Meta, error) {
	var m Meta
	b, err := os.ReadFile(filepath.Join(dir, MetaFile))
	if err != nil {
		return m, err
	}
	return m, json.Unmarshal(b, &m)
}

// Filter selects documents by structural attributes. Syntax: a comma
// separated list of conditions that must all hold; each is
// "attr=value" (exact), "attr!=value" or "attr~regexp". Attribute names may
// omit the structure prefix ("genre=auto" matches "doc.genre").
type Filter struct {
	conds []cond
}

type cond struct {
	attr string
	op   string
	val  string
	re   *regexp.Regexp
}

// ParseFilter parses a filter expression; an empty string matches all docs.
func ParseFilter(s string) (*Filter, error) {
	f := &Filter{}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		var c cond
		for _, op := range []string{"!=", "~", "="} {
			if i := strings.Index(part, op); i > 0 {
				c = cond{attr: strings.TrimSpace(part[:i]), op: op, val: strings.TrimSpace(part[i+len(op):])}
				break
			}
		}
		if c.op == "" {
			return nil, fmt.Errorf("data: bad filter condition %q", part)
		}
		if c.op == "~" {
			re, err := regexp.Compile(c.val)
			if err != nil {
				return nil, err
			}
			c.re = re
		}
		f.conds = append(f.conds, c)
	}
	return f, nil
}

func lookup(attrs map[string]string, name string) (string, bool) {
	if v, ok := attrs[name]; ok {
		return v, true
	}
	if !strings.Contains(name, ".") {
		for k, v := range attrs {
			if i := strings.LastIndexByte(k, '.'); i >= 0 && k[i+1:] == name {
				return v, true
			}
		}
	}
	return "", false
}

// Match reports whether a document's attributes satisfy the filter.
func (f *Filter) Match(attrs map[string]string) bool {
	for _, c := range f.conds {
		v, ok := lookup(attrs, c.attr)
		switch c.op {
		case "=":
			if !ok || v != c.val {
				return false
			}
		case "!=":
			if ok && v == c.val {
				return false
			}
		case "~":
			if !ok || !c.re.MatchString(v) {
				return false
			}
		}
	}
	return true
}

// Span is a token range [Off, Off+Len).
type Span struct{ Off, Len int }

// Spans returns the token ranges of documents in split matching f.
func Spans(docs []DocEntry, split string, f *Filter) []Span {
	var out []Span
	for _, d := range docs {
		if d.Split == split && (f == nil || f.Match(d.Attrs)) {
			out = append(out, Span{d.Off, d.Len})
		}
	}
	return out
}

// AttrValues summarises attribute values present in the index (for the
// GUI): attr -> value -> number of docs. Attributes with too many distinct
// values (e.g. ids) are dropped.
func AttrValues(docs []DocEntry, maxValues int) map[string]map[string]int {
	out := map[string]map[string]int{}
	for _, d := range docs {
		for k, v := range d.Attrs {
			m := out[k]
			if m == nil {
				m = map[string]int{}
				out[k] = m
			}
			if len(m) <= maxValues {
				m[v]++
			}
		}
	}
	for k, m := range out {
		if len(m) > maxValues {
			delete(out, k)
		}
	}
	return out
}

// Loader samples training windows from a token stream.
type Loader struct {
	Tokens []uint16
	spans  []Span // optional restriction to a subcorpus
	cum    []int  // cumulative usable lengths of spans
	rng    *rand.Rand
}

// NewLoader creates a loader over tokens; if spans is non-empty, windows
// are drawn only from inside those spans (weighted by length).
func NewLoader(tokens []uint16, spans []Span, seed uint64) *Loader {
	l := &Loader{Tokens: tokens, rng: rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))}
	if len(spans) > 0 {
		l.spans = spans
		l.cum = make([]int, len(spans))
		s := 0
		for i, sp := range spans {
			s += sp.Len
			l.cum[i] = s
		}
	}
	return l
}

// Batch fills x and y (each b*t) with input windows and next-token targets.
func (l *Loader) Batch(b, t int, x, y []int32) {
	n := len(l.Tokens)
	for i := 0; i < b; i++ {
		var start int
		if l.spans == nil {
			start = l.rng.IntN(n - t - 1)
		} else {
			// pick a position inside the subcorpus, then take a window
			// starting there (it may run past the span end, which is fine).
			p := l.rng.IntN(l.cum[len(l.cum)-1])
			k := sort.SearchInts(l.cum, p+1)
			sp := l.spans[k]
			prev := 0
			if k > 0 {
				prev = l.cum[k-1]
			}
			start = sp.Off + (p - prev)
			start = min(start, n-t-1)
		}
		for j := 0; j < t; j++ {
			x[i*t+j] = int32(l.Tokens[start+j])
			y[i*t+j] = int32(l.Tokens[start+j+1])
		}
	}
}

// Forms maps a lowercased lemma to its word forms (most frequent first).
type Forms map[string][]string

// ReadForms loads forms.tsv (lemma \t form \t count).
func ReadForms(dir string) (Forms, error) {
	f, err := os.Open(filepath.Join(dir, FormsFile))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ParseForms(f)
}

// ParseForms reads a forms index (lemma TAB form TAB count per line).
func ParseForms(r io.Reader) (Forms, error) {
	out := Forms{}
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		parts := strings.Split(sc.Text(), "\t")
		if len(parts) < 2 {
			continue
		}
		out[parts[0]] = append(out[parts[0]], parts[1])
	}
	return out, sc.Err()
}

// WriteForms writes the lemma -> form counts, keeping forms seen at least
// minCount times.
func WriteForms(path string, counts map[string]map[string]int, minCount int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	lemmas := make([]string, 0, len(counts))
	for l := range counts {
		lemmas = append(lemmas, l)
	}
	sort.Strings(lemmas)
	for _, l := range lemmas {
		type fc struct {
			f string
			c int
		}
		var fs []fc
		for form, c := range counts[l] {
			if c >= minCount {
				fs = append(fs, fc{form, c})
			}
		}
		sort.Slice(fs, func(i, j int) bool { return fs[i].c > fs[j].c || fs[i].c == fs[j].c && fs[i].f < fs[j].f })
		for _, x := range fs {
			w.WriteString(l + "\t" + x.f + "\t" + strconv.Itoa(x.c) + "\n")
		}
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
