package vert

import (
	"io"
	"slices"
	"strings"
)

// Options controls how a vertical stream is turned into plain text documents.
type Options struct {
	WordCol   int    // column holding the word form (default 0)
	LemmaCol  int    // column holding the lemma, -1 if not available
	DocStruct string // structure delimiting documents (default "doc")
	// ParStruct lists structures whose end produces a newline (default
	// "p"); empty tags such as <lb/> (line break) count too.
	ParStruct []string
	// StanzaStruct lists structures whose end produces an empty line, e.g.
	// stanzas in poetry (with the verse structure in ParStruct).
	StanzaStruct []string
	// StanzaMinLines: a stanza structure holding fewer lines only ends the
	// line (0 = 1). Some poetry corpora wrap every verse in its own <p>.
	StanzaMinLines int
	Glue           string // name of the glue tag (default "g")
	// MaxDocBytes splits long documents at paragraph boundaries, so whole
	// books are never held in memory and the validation split and subcorpus
	// sampling get many chunks (default 64 KiB).
	MaxDocBytes int
}

// DefaultOptions returns the options matching a typical Manatee
// style vertical (word, lemma, tag, ...).
func DefaultOptions() Options {
	return Options{WordCol: 0, LemmaCol: 1, DocStruct: "doc", ParStruct: []string{"p"}, Glue: "g", MaxDocBytes: 64 << 10}
}

// Doc is a plain-text document reconstructed from the vertical.
type Doc struct {
	// Attrs holds the attributes of the document structure and all
	// enclosing structures as "struct.attr" keys, e.g. "doc.genre".
	Attrs map[string]string
	Text  string
	// Pairs holds (lemma, word) for every token when LemmaCol >= 0.
	Pairs [][2]string
	// Tokens is the number of corpus positions in the document.
	Tokens int
}

type openStruct struct {
	name  string
	attrs map[string]string
}

type docBuilder struct {
	opts      Options
	stack     []openStruct
	sb        strings.Builder
	pairs     [][2]string
	tokens    int
	needSpace bool
	glued     bool
	attrs     map[string]string
	lines     int // lines ended since the last stanza break
}

func (b *docBuilder) flattenAttrs() map[string]string {
	m := map[string]string{}
	for _, s := range b.stack {
		for k, v := range s.attrs {
			m[s.name+"."+k] = v
		}
	}
	return m
}

func (b *docBuilder) emit(fn func(*Doc) error) error {
	text := strings.TrimRight(b.sb.String(), " \n")
	if text == "" {
		b.reset()
		return nil
	}
	d := &Doc{Attrs: b.attrs, Text: text, Pairs: b.pairs, Tokens: b.tokens}
	if d.Attrs == nil {
		d.Attrs = map[string]string{}
	}
	b.reset()
	return fn(d)
}

func (b *docBuilder) reset() {
	b.sb.Reset()
	b.pairs = nil
	b.tokens = 0
	b.needSpace = false
	b.glued = false
	b.lines = 0
}

// endLine ends the current line (if it has text); it reports whether the
// document has grown big enough to be split.
func (b *docBuilder) endLine() bool {
	if !b.needSpace {
		return false
	}
	b.sb.WriteByte('\n')
	b.needSpace, b.glued = false, false
	b.lines++
	return b.sb.Len() >= b.opts.MaxDocBytes
}

// split emits the document so far and continues with the same attributes.
func (b *docBuilder) split(fn func(*Doc) error) error {
	attrs := b.attrs
	err := b.emit(fn)
	b.attrs = attrs
	return err
}

// Docs reads the whole stream and calls fn for every document.
func (r *Reader) Docs(opts Options, fn func(*Doc) error) error {
	if opts.DocStruct == "" {
		opts.DocStruct = "doc"
	}
	if opts.Glue == "" {
		opts.Glue = "g"
	}
	if opts.MaxDocBytes <= 0 {
		opts.MaxDocBytes = 64 << 10
	}
	b := &docBuilder{opts: opts}
	for {
		ev, err := r.Next()
		if err == io.EOF {
			return b.emit(fn)
		}
		if err != nil {
			return err
		}
		switch ev.Kind {
		case Token:
			if opts.WordCol >= len(ev.Cols) {
				continue
			}
			w := ev.Cols[opts.WordCol]
			if b.needSpace && !b.glued {
				b.sb.WriteByte(' ')
			}
			b.sb.WriteString(w)
			b.needSpace, b.glued = true, false
			b.tokens++
			if opts.LemmaCol >= 0 && opts.LemmaCol < len(ev.Cols) {
				b.pairs = append(b.pairs, [2]string{ev.Cols[opts.LemmaCol], w})
			}
		case EmptyTag:
			if ev.Name == opts.Glue {
				b.glued = true
			} else if slices.Contains(opts.ParStruct, ev.Name) && b.endLine() {
				if err := b.split(fn); err != nil {
					return err
				}
			}
		case OpenTag:
			if ev.Name == opts.DocStruct {
				if err := b.emit(fn); err != nil {
					return err
				}
			}
			b.stack = append(b.stack, openStruct{ev.Name, ev.Attrs})
			if ev.Name == opts.DocStruct {
				b.attrs = b.flattenAttrs()
			}
		case CloseTag:
			// Pop up to and including the innermost matching structure;
			// tolerate badly nested input.
			for i := len(b.stack) - 1; i >= 0; i-- {
				if b.stack[i].name == ev.Name {
					b.stack = b.stack[:i]
					break
				}
			}
			if ev.Name == opts.DocStruct {
				if err := b.emit(fn); err != nil {
					return err
				}
				b.attrs = nil
			} else if slices.Contains(opts.StanzaStruct, ev.Name) {
				// end the current line (if any) and leave one empty line,
				// unless the stanza is too short to be one
				b.endLine()
				if txt := b.sb.String(); len(txt) > 0 && !strings.HasSuffix(txt, "\n\n") && b.lines >= max(1, opts.StanzaMinLines) {
					b.sb.WriteByte('\n')
				}
				b.lines = 0
				b.needSpace, b.glued = false, false
				if b.sb.Len() >= opts.MaxDocBytes {
					if err := b.split(fn); err != nil {
						return err
					}
				}
			} else if slices.Contains(opts.ParStruct, ev.Name) && b.endLine() {
				if err := b.split(fn); err != nil {
					return err
				}
			}
		}
	}
}
