// Package vert reads corpora in the Manatee/Sketch Engine "vertical" format:
// one token per line with tab separated positional attributes (word, lemma,
// tag, ...), interleaved with XML-like structure tags such as
// <doc id="1" genre="news">, <p>, <s>, </s>, and the glue tag <g/>, which
// means "no space between the neighbouring tokens".
package vert

import (
	"bufio"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"strings"
)

// Kind is the type of a vertical file line.
type Kind int

const (
	Token    Kind = iota // a corpus position (Cols holds its attributes)
	OpenTag              // <name attr="v">
	CloseTag             // </name>
	EmptyTag             // <name ... /> (e.g. <g/>)
)

// Event is one parsed line of a vertical file.
type Event struct {
	Kind  Kind
	Name  string            // structure name for tags
	Attrs map[string]string // structure attributes for OpenTag/EmptyTag
	Cols  []string          // positional attributes for Token
	Line  int
	Raw   string // the line as read (without the line terminator)
}

// Reader parses a vertical stream line by line.
type Reader struct {
	sc   *bufio.Scanner
	line int
}

// NewReader creates a Reader over r.
func NewReader(r io.Reader) *Reader {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	return &Reader{sc: sc}
}

// Open opens a vertical file; files ending in .gz are decompressed.
func Open(path string) (*Reader, io.Closer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	if strings.HasSuffix(path, ".gz") {
		gz, err := gzip.NewReader(bufio.NewReaderSize(f, 1<<20))
		if err != nil {
			f.Close()
			return nil, nil, err
		}
		return NewReader(gz), multiCloser{gz, f}, nil
	}
	return NewReader(bufio.NewReaderSize(f, 1<<20)), f, nil
}

type multiCloser []io.Closer

func (m multiCloser) Close() error {
	var first error
	for _, c := range m {
		if err := c.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// Next returns the next event, or io.EOF at the end of input. Blank lines
// are skipped.
func (r *Reader) Next() (Event, error) {
	for r.sc.Scan() {
		r.line++
		s := strings.TrimRight(r.sc.Text(), "\r")
		if s == "" {
			continue
		}
		if ev, ok := parseTag(s); ok {
			ev.Line, ev.Raw = r.line, s
			return ev, nil
		}
		cols := strings.Split(s, "\t")
		for i, c := range cols {
			cols[i] = Unescape(c)
		}
		return Event{Kind: Token, Cols: cols, Line: r.line, Raw: s}, nil
	}
	if err := r.sc.Err(); err != nil {
		return Event{}, fmt.Errorf("vert: line %d: %w", r.line, err)
	}
	return Event{}, io.EOF
}

func isNameChar(c byte, first bool) bool {
	switch {
	case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c == '_':
		return true
	case !first && (c >= '0' && c <= '9' || c == '-' || c == '.' || c == ':'):
		return true
	}
	return false
}

// parseTag recognises structure lines. A token whose word is literally "<"
// (unescaped) is not mistaken for a tag because a tag must be well formed.
func parseTag(s string) (Event, bool) {
	if len(s) < 3 || s[0] != '<' || s[len(s)-1] != '>' || strings.IndexByte(s, '\t') >= 0 {
		return Event{}, false
	}
	body := s[1 : len(s)-1]
	ev := Event{Kind: OpenTag}
	if body[0] == '/' {
		ev.Kind = CloseTag
		body = body[1:]
	} else if body[len(body)-1] == '/' {
		ev.Kind = EmptyTag
		body = strings.TrimSpace(body[:len(body)-1])
	}
	i := 0
	for i < len(body) && isNameChar(body[i], i == 0) {
		i++
	}
	if i == 0 {
		return Event{}, false
	}
	ev.Name = body[:i]
	rest := strings.TrimSpace(body[i:])
	if ev.Kind == CloseTag {
		return ev, rest == ""
	}
	attrs, ok := parseAttrs(rest)
	if !ok {
		return Event{}, false
	}
	ev.Attrs = attrs
	return ev, true
}

func parseAttrs(s string) (map[string]string, bool) {
	attrs := map[string]string{}
	for {
		s = strings.TrimLeft(s, " \t")
		if s == "" {
			return attrs, true
		}
		i := 0
		for i < len(s) && isNameChar(s[i], i == 0) {
			i++
		}
		if i == 0 {
			return nil, false
		}
		name := s[:i]
		s = strings.TrimLeft(s[i:], " ")
		if s == "" || s[0] != '=' {
			return nil, false
		}
		s = strings.TrimLeft(s[1:], " ")
		if s == "" || (s[0] != '"' && s[0] != '\'') {
			return nil, false
		}
		q := s[0]
		end := strings.IndexByte(s[1:], q)
		if end < 0 {
			return nil, false
		}
		attrs[name] = Unescape(s[1 : 1+end])
		s = s[end+2:]
	}
}

var unescaper = strings.NewReplacer("&lt;", "<", "&gt;", ">", "&quot;", `"`, "&apos;", "'", "&amp;", "&")

// Unescape replaces the XML entities commonly used in vertical files.
func Unescape(s string) string {
	if strings.IndexByte(s, '&') < 0 {
		return s
	}
	return unescaper.Replace(s)
}
