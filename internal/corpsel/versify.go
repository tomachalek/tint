package corpsel

import (
	"slices"
	"strings"
	"unicode"

	"tint/internal/vert"
)

// VerseOptions controls how prose is cut into verse.
type VerseOptions struct {
	Line   string // verse structure written (default "l")
	Stanza string // stanza structure written (default "lg")
	// Par lists input structures whose end also ends a stanza (default "p").
	Par []string
	// A line ends after a comma-like mark once it has MinWords words, and
	// is cut before a word once it has MaxWords. Between the middle of the
	// range and MaxWords it is cut before a conjunction or preposition
	// (tags starting with J or R, if the tag column is known).
	MinWords, MaxWords int
	// A stanza ends after a sentence once it has MinLines lines, and is
	// cut after MaxLines in any case.
	MinLines, MaxLines int
}

func (v *VerseOptions) defaults() {
	if v.Line == "" {
		v.Line = "l"
	}
	if v.Stanza == "" {
		v.Stanza = "lg"
	}
	if v.Par == nil {
		v.Par = []string{"p"}
	}
	if v.MinWords <= 0 {
		v.MinWords = 3
	}
	if v.MaxWords < v.MinWords {
		v.MaxWords = max(8, v.MinWords)
	}
	if v.MinLines <= 0 {
		v.MinLines = 4
	}
	if v.MaxLines < v.MinLines {
		v.MaxLines = max(6, v.MinLines)
	}
}

type versifier struct {
	o      VerseOptions
	sel    *Options
	put    func(string)
	line   []string // raw lines of the current verse
	words  int
	stanza [][]string
	glue   bool // a glue tag precedes the next token
	// pending: the line is complete, but closing punctuation may still
	// follow; it is cut before the next token that is not closing.
	pending     bool
	sentenceEnd bool
}

func newVersifier(o VerseOptions, sel *Options, put func(string)) *versifier {
	o.defaults()
	return &versifier{o: o, sel: sel, put: put}
}

const (
	sentenceMarks = ".!?…"
	clauseMarks   = ",;:–—"
	closingMarks  = `"“”‘’»)]'` + sentenceMarks + clauseMarks
)

func onlyRunesOf(w, set string) bool {
	if w == "" {
		return false
	}
	for _, r := range w {
		if !strings.ContainsRune(set, r) {
			return false
		}
	}
	return true
}

func isWord(w string) bool {
	return strings.IndexFunc(w, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) >= 0
}

func (v *versifier) event(ev *vert.Event) {
	switch ev.Kind {
	case vert.EmptyTag:
		if ev.Name == v.sel.Glue {
			v.glue = true
		}
	case vert.CloseTag:
		if slices.Contains(v.o.Par, ev.Name) {
			v.endLine()
			v.endStanza()
		}
	case vert.Token:
		v.token(ev)
	}
}

func (v *versifier) token(ev *vert.Event) {
	w := col(ev.Cols, v.sel.WordCol)
	closing := onlyRunesOf(w, closingMarks)
	if v.pending && !closing {
		v.endLine()
	}
	if !v.pending && isWord(w) && v.words > 0 {
		tag := col(ev.Cols, v.sel.TagCol)
		mid := (v.o.MinWords + v.o.MaxWords + 1) / 2
		if v.words >= v.o.MaxWords || v.words >= mid && (strings.HasPrefix(tag, "J") || strings.HasPrefix(tag, "R")) {
			v.endLine()
		}
	}
	if v.glue && len(v.line) > 0 {
		v.line = append(v.line, "<"+v.sel.Glue+"/>")
	}
	v.glue = false
	v.line = append(v.line, ev.Raw)
	if isWord(w) {
		v.words++
	}
	switch {
	case onlyRunesOf(w, sentenceMarks) && v.words >= 2:
		v.pending, v.sentenceEnd = true, true
	case onlyRunesOf(w, clauseMarks) && v.words >= v.o.MinWords:
		v.pending = true
	}
}

func (v *versifier) endLine() {
	if len(v.line) > 0 {
		v.stanza = append(v.stanza, v.line)
		n := len(v.stanza)
		if n >= v.o.MaxLines || v.sentenceEnd && n >= v.o.MinLines {
			v.endStanza()
		}
	}
	v.line, v.words, v.pending, v.sentenceEnd, v.glue = nil, 0, false, false, false
}

func (v *versifier) endStanza() {
	if len(v.stanza) == 0 {
		return
	}
	v.put("<" + v.o.Stanza + ">")
	for _, l := range v.stanza {
		v.put("<" + v.o.Line + ">")
		for _, s := range l {
			v.put(s)
		}
		v.put("</" + v.o.Line + ">")
	}
	v.put("</" + v.o.Stanza + ">")
	v.stanza = nil
}

func (v *versifier) flush() {
	v.endLine()
	v.endStanza()
}
