// Command tint-select extracts the parts of vertical corpora that are dense
// in dictionary words and writes them as a new vertical, optionally cut
// into verse lines and stanzas.
//
// Typical use: pick texts about computers from a general corpus and mix them into a
// poetry corpus, so a model trained on it can write poems about machines:
//
//	tint-select -lex-file cyber.txt -unit p -min-distinct 2 -budget 6000000 \
//	    -versify -o cyber-verse.vert general.vert
//	tint prep -par l -stanza lg -o bard poetry1.vert poetry2.vert cyber-verse.vert
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"tint/internal/corpsel"
)

func main() {
	fs := flag.NewFlagSet("tint-select", flag.ExitOnError)
	lexS := fs.String("lex", "", `dictionary, e.g. "počítač, kyberneti*, robot 2" (lemmas or forms; * = prefix; optional weight)`)
	lexF := fs.String("lex-file", "", "dictionary file, one 'word [weight]' per line, # comments")
	out := fs.String("o", "-", "output vertical (- = stdout)")
	var o corpsel.Options
	fs.IntVar(&o.WordCol, "word-col", 0, "column of the word form")
	fs.IntVar(&o.LemmaCol, "lemma-col", 1, "column of the lemma (-1 = match word forms only)")
	fs.IntVar(&o.TagCol, "tag-col", -1, "column of the positional tag, helps -versify cut before conjunctions/prepositions")
	fs.StringVar(&o.Doc, "doc", "doc", "document structure")
	fs.StringVar(&o.Unit, "unit", "", "structure scored and selected, e.g. text or p (default: the document; books are too long to be dense)")
	fs.IntVar(&o.MinTokens, "min-tokens", 20, "ignore units with fewer positions")
	fs.IntVar(&o.MinDistinct, "min-distinct", 2, "require at least this many different dictionary words in a unit")
	fs.Float64Var(&o.MinDensity, "min-density", 20, "require at least this many (weighted) dictionary hits per 1000 positions")
	fs.IntVar(&o.Budget, "budget", 0, "take the densest units up to this many positions in total (0 = all passing)")
	fs.IntVar(&o.MaxPositions, "max", 0, "read at most this many positions of each input (testing)")
	dry := fs.Bool("dry", false, "only score: print how many units/positions pass various densities, write nothing")
	versify := fs.Bool("versify", false, "cut the selected prose into verse lines and stanzas")
	var vo corpsel.VerseOptions
	fs.StringVar(&vo.Line, "line-struct", "l", "-versify: verse structure to write")
	fs.StringVar(&vo.Stanza, "stanza-struct", "lg", "-versify: stanza structure to write")
	par := fs.String("par", "p", "-versify: comma separated input structures whose end also ends a stanza")
	fs.IntVar(&vo.MinWords, "min-words", 3, "-versify: end a line at a comma only after this many words")
	fs.IntVar(&vo.MaxWords, "max-words", 8, "-versify: cut lines longer than this")
	fs.IntVar(&vo.MinLines, "min-lines", 4, "-versify: end a stanza at a sentence end after this many lines")
	fs.IntVar(&vo.MaxLines, "max-lines", 6, "-versify: cut stanzas longer than this")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: tint-select -lex-file words.txt [flags] corpus.vert[.gz] ... > subset.vert

Scores every unit (document, or a structure given by -unit) by the density of
dictionary words and writes the densest ones as a new vertical. Units of one
document that are selected next to each other stay together in one document.
With -versify the selected prose is cut into short lines (<l>) and stanzas
(<lg>), so it looks like poetry to "tint prep -par l -stanza lg".`)
		fs.PrintDefaults()
	}
	fs.Parse(os.Args[1:])
	if fs.NArg() == 0 || (*lexS == "" && *lexF == "") {
		fs.Usage()
		os.Exit(2)
	}
	if err := run(fs.Args(), *lexS, *lexF, *out, *dry, *versify, *par, o, vo); err != nil {
		fmt.Fprintln(os.Stderr, "tint-select:", err)
		os.Exit(1)
	}
}

func run(inputs []string, lexS, lexF, out string, dry, versify bool, par string, o corpsel.Options, vo corpsel.VerseOptions) error {
	var lex *corpsel.Lexicon
	var err error
	if lexF != "" {
		lex, err = corpsel.LoadLexicon(lexF)
	} else {
		lex, err = corpsel.ParseLexicon(lexS)
	}
	if err != nil {
		return err
	}
	if versify {
		vo.Par = strings.Split(par, ",")
		o.Versify = &vo
	}
	o.Log = os.Stderr
	start := time.Now()
	fmt.Fprintf(os.Stderr, "dictionary: %d entries; pass 1: scoring units\n", lex.Size())
	res, err := corpsel.Score(inputs, lex, o)
	if err != nil {
		return err
	}
	res.Choose(o)
	fmt.Fprintf(os.Stderr, "read %d positions in %d units (%s)\n", res.Positions, res.Units, time.Since(start).Truncate(time.Second))
	fmt.Fprint(os.Stderr, res.Histogram(o))
	fmt.Fprintf(os.Stderr, "selected %d of %d eligible units, %d positions (%.2f%% of the input)\n",
		res.Selected, res.Eligible, res.SelectedPositions, 100*float64(res.SelectedPositions)/float64(max(1, res.Positions)))
	if dry {
		return nil
	}
	var w io.Writer = os.Stdout
	if out != "-" {
		f, err := os.Create(out)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	fmt.Fprintln(os.Stderr, "pass 2: writing; the first selected units:")
	if err := corpsel.Write(inputs, res, o, w); err != nil {
		return err
	}
	if f, ok := w.(*os.File); ok && out != "-" {
		if err := f.Sync(); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "done in %s\n", time.Since(start).Truncate(time.Second))
	return nil
}
