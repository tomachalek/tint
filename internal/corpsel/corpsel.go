// Package corpsel selects the parts of a vertical corpus that are dense in
// words from a dictionary (e.g. texts about computers in a general corpus)
// and writes them out as a new vertical, optionally "versified": prose cut
// into short lines and stanzas, so it can be mixed into a poetry corpus
// without teaching the model that those words only occur in prose.
//
// Selection works in two passes over the input: the first one scores every
// unit (a structure such as doc, text or p), the second one copies the
// chosen units.
package corpsel

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"

	"tint/internal/vert"
)

// Lexicon matches lemmas or word forms (case-insensitively). An entry
// ending in "*" matches every word starting with the rest.
type Lexicon struct {
	exact    map[string]float32
	prefixes []prefix
}

type prefix struct {
	p string
	w float32
}

// ParseLexicon reads entries like "počítač, kyberneti* 2, robot" or one
// "word [weight]" per line; a missing weight means 1. Lines starting with #
// are comments.
func ParseLexicon(s string) (*Lexicon, error) {
	l := &Lexicon{exact: map[string]float32{}}
	var lines []string
	for _, ln := range strings.Split(s, "\n") {
		if t := strings.TrimSpace(ln); !strings.HasPrefix(t, "#") {
			lines = append(lines, ln)
		}
	}
	for _, entry := range strings.FieldsFunc(strings.Join(lines, "\n"), func(r rune) bool { return r == ',' || r == '\n' || r == ';' }) {
		f := strings.Fields(entry)
		if len(f) == 0 {
			continue
		}
		w := float32(1)
		if len(f) > 1 {
			v, err := strconv.ParseFloat(f[1], 32)
			if err != nil {
				return nil, fmt.Errorf("corpsel: bad weight in %q", entry)
			}
			w = float32(v)
		}
		word := strings.ToLower(f[0])
		if p, ok := strings.CutSuffix(word, "*"); ok && p != "" {
			l.prefixes = append(l.prefixes, prefix{p, w})
		} else {
			l.exact[word] = w
		}
	}
	if len(l.exact)+len(l.prefixes) == 0 {
		return nil, fmt.Errorf("corpsel: empty lexicon")
	}
	return l, nil
}

// LoadLexicon reads a lexicon file (see ParseLexicon).
func LoadLexicon(path string) (*Lexicon, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ParseLexicon(string(b))
}

// Size is the number of entries.
func (l *Lexicon) Size() int { return len(l.exact) + len(l.prefixes) }

// Match returns the weight of the first matching key (0, false if none);
// the keys are tried in order (typically lemma, then word form).
func (l *Lexicon) Match(keys ...string) (string, float32, bool) {
	for _, k := range keys {
		if k == "" {
			continue
		}
		k = strings.ToLower(k)
		if w, ok := l.exact[k]; ok {
			return k, w, true
		}
		for _, p := range l.prefixes {
			if strings.HasPrefix(k, p.p) {
				return k, p.w, true
			}
		}
	}
	return "", 0, false
}

// Options configures a selection.
type Options struct {
	WordCol  int    // column of the word form
	LemmaCol int    // column of the lemma (-1: match word forms only)
	TagCol   int    // column of the morphological tag (-1: none); used by Versify
	Doc      string // document structure (default "doc")
	// Unit is the structure that is scored and selected (default: Doc).
	// Consecutive selected units of one document are written as one document.
	Unit string
	Glue string // glue tag (default "g")

	MinTokens   int     // ignore units shorter than this
	MinDistinct int     // ... or with fewer distinct dictionary words
	MinDensity  float64 // ... or with a lower density (weighted hits per 1000 positions)
	// Budget caps the selected positions: the densest units are taken
	// first. 0 = take every unit passing the thresholds.
	Budget int
	// MaxPositions stops reading each input after this many positions (testing).
	MaxPositions int

	Versify *VerseOptions // nil: copy units verbatim

	Log io.Writer
}

func (o *Options) defaults() {
	if o.Doc == "" {
		o.Doc = "doc"
	}
	if o.Unit == "" {
		o.Unit = o.Doc
	}
	if o.Glue == "" {
		o.Glue = "g"
	}
	if o.Log == nil {
		o.Log = io.Discard
	}
}

// UnitStat is the score of one unit.
type UnitStat struct {
	Tokens   int
	Hits     float32 // sum of weights of matching positions
	Distinct int     // distinct matching words
}

// Density is the weighted hits per 1000 positions.
func (u UnitStat) Density() float64 {
	if u.Tokens == 0 {
		return 0
	}
	return float64(u.Hits) * 1000 / float64(u.Tokens)
}

// Result summarises a selection.
type Result struct {
	Units, Eligible, Selected int
	Positions                 int // all positions read
	SelectedPositions         int
	Stats                     []UnitStat // per unit, in corpus order
	Chosen                    []bool
}

// walk calls fn for each event of all inputs; unit is the index of the
// unit the event belongs to (-1 outside units), opening/closing tags of
// the unit itself included.
func walk(inputs []string, o *Options, fn func(ev *vert.Event, unit int) error) (int, error) {
	unit := -1
	next := 0
	positions := 0
	for _, in := range inputs {
		r, c, err := vert.Open(in)
		if err != nil {
			return positions, err
		}
		filePos := 0
		depth := 0 // nesting depth of the unit structure (tolerates badly nested input)
		for {
			ev, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				c.Close()
				return positions, fmt.Errorf("%s: %w", in, err)
			}
			if ev.Kind == vert.Token {
				if o.MaxPositions > 0 && filePos >= o.MaxPositions {
					break
				}
				filePos++
				positions++
			}
			if ev.Kind == vert.OpenTag && ev.Name == o.Unit {
				if depth == 0 {
					unit = next
					next++
				}
				depth++
			}
			if err := fn(&ev, unit); err != nil {
				c.Close()
				return positions, err
			}
			if ev.Kind == vert.CloseTag && ev.Name == o.Unit && depth > 0 {
				depth--
				if depth == 0 {
					unit = -1
				}
			}
		}
		c.Close()
		if unit >= 0 { // unit left open at the end of a file
			unit = -1
			if err := fn(&vert.Event{Kind: vert.CloseTag, Name: o.Unit, Raw: "</" + o.Unit + ">"}, next-1); err != nil {
				return positions, err
			}
		}
	}
	return positions, nil
}

// Score reads the inputs and scores every unit (pass 1).
func Score(inputs []string, lex *Lexicon, o Options) (*Result, error) {
	o.defaults()
	res := &Result{}
	var seen map[string]bool
	pos, err := walk(inputs, &o, func(ev *vert.Event, unit int) error {
		if unit < 0 {
			return nil
		}
		if unit == len(res.Stats) {
			res.Stats = append(res.Stats, UnitStat{})
			seen = map[string]bool{}
		}
		if ev.Kind != vert.Token {
			return nil
		}
		st := &res.Stats[unit]
		st.Tokens++
		if k, w, ok := lex.Match(col(ev.Cols, o.LemmaCol), col(ev.Cols, o.WordCol)); ok {
			st.Hits += w
			if !seen[k] {
				seen[k] = true
				st.Distinct++
			}
		}
		return nil
	})
	res.Positions = pos
	res.Units = len(res.Stats)
	return res, err
}

func col(cols []string, i int) string {
	if i < 0 || i >= len(cols) {
		return ""
	}
	return cols[i]
}

// Choose marks the units to write: those passing the thresholds, densest
// first until the budget is used up.
func (res *Result) Choose(o Options) {
	var idx []int
	for i, s := range res.Stats {
		if s.Tokens >= max(1, o.MinTokens) && s.Distinct >= o.MinDistinct && s.Density() >= o.MinDensity && s.Hits > 0 {
			idx = append(idx, i)
		}
	}
	res.Eligible = len(idx)
	sort.SliceStable(idx, func(a, b int) bool { return res.Stats[idx[a]].Density() > res.Stats[idx[b]].Density() })
	res.Chosen = make([]bool, len(res.Stats))
	res.Selected, res.SelectedPositions = 0, 0
	for _, i := range idx {
		if o.Budget > 0 && res.SelectedPositions+res.Stats[i].Tokens > o.Budget {
			if res.SelectedPositions > 0 {
				continue // a smaller unit may still fit
			}
		}
		res.Chosen[i] = true
		res.Selected++
		res.SelectedPositions += res.Stats[i].Tokens
	}
}

// Histogram returns a text table of how many units and positions pass
// increasing density thresholds (for picking -min-density).
func (res *Result) Histogram(o Options) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "%10s %10s %12s\n", "density≥", "units", "positions")
	for _, th := range []float64{1, 2, 5, 10, 20, 30, 50, 75, 100, 150} {
		n, p := 0, 0
		for _, s := range res.Stats {
			if s.Tokens >= max(1, o.MinTokens) && s.Distinct >= o.MinDistinct && s.Density() >= th {
				n++
				p += s.Tokens
			}
		}
		fmt.Fprintf(&sb, "%10g %10d %12d\n", th, n, p)
	}
	return sb.String()
}

// Write copies the chosen units to w (pass 2). Units that are not whole
// documents are wrapped in a copy of their document's opening tag.
func Write(inputs []string, res *Result, o Options, w io.Writer) error {
	o.defaults()
	bw := bufio.NewWriterSize(w, 1<<20)
	var docOpen string // raw opening tag of the current document
	wrapped := false   // a <doc> written by us is open
	lastUnit := -1     // last written unit
	var vs *versifier
	samples := 0
	var sample []string
	put := func(s string) { bw.WriteString(s); bw.WriteByte('\n') }
	closeWrap := func() {
		if wrapped {
			put("</" + o.Doc + ">")
			wrapped = false
		}
	}
	_, err := walk(inputs, &o, func(ev *vert.Event, unit int) error {
		if ev.Kind == vert.OpenTag && ev.Name == o.Doc {
			closeWrap()
			docOpen = ev.Raw
		}
		if unit < 0 || !res.Chosen[unit] {
			if unit >= 0 && unit != lastUnit {
				closeWrap() // a gap: the next selected unit starts a new document
				lastUnit = unit
			}
			if ev.Kind == vert.CloseTag && ev.Name == o.Doc {
				closeWrap()
			}
			return nil
		}
		if unit != lastUnit { // start of a chosen unit
			lastUnit = unit
			if o.Unit != o.Doc && !wrapped {
				if docOpen != "" {
					put(docOpen)
				} else {
					put("<" + o.Doc + ">")
				}
				wrapped = true
			}
			if o.Versify != nil {
				vs = newVersifier(*o.Versify, &o, put)
			}
			sample = sample[:0]
		}
		if ev.Kind == vert.Token && len(sample) < 25 {
			sample = append(sample, col(ev.Cols, o.WordCol))
		}
		isEnd := ev.Kind == vert.CloseTag && ev.Name == o.Unit
		if vs == nil {
			put(ev.Raw)
		} else if o.Unit == o.Doc && ev.Kind == vert.OpenTag && ev.Name == o.Doc {
			put(ev.Raw)
		} else {
			vs.event(ev)
			if isEnd {
				vs.flush()
				if o.Unit == o.Doc {
					put(ev.Raw)
				}
			}
		}
		if isEnd && samples < 8 {
			samples++
			fmt.Fprintf(o.Log, "  [density %5.1f, %d words] %s …\n", res.Stats[unit].Density(),
				res.Stats[unit].Distinct, strings.Join(sample, " "))
		}
		return nil
	})
	closeWrap()
	if err != nil {
		return err
	}
	return bw.Flush()
}
