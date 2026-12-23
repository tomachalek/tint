package data

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"tint/internal/bpe"
	"tint/internal/vert"
)

// PrepOptions configures Prep.
type PrepOptions struct {
	Inputs    []string // vertical files (.gz allowed)
	OutDir    string
	VocabSize int
	Vert      vert.Options
	// MaxPositions stops reading after this many corpus positions (0 = all).
	MaxPositions int
	// ValEvery puts every n-th document into the validation split.
	ValEvery int
	// MinPairCount ignores rare pre-tokens when training BPE.
	MinPairCount int64
	Log          io.Writer
}

func (o *PrepOptions) logf(format string, args ...any) {
	if o.Log != nil {
		fmt.Fprintf(o.Log, format, args...)
	}
}

// eachDoc streams the documents of all inputs, honouring MaxPositions.
func eachDoc(o *PrepOptions, fn func(*vert.Doc) error) (int, error) {
	pos := 0
	stop := fmt.Errorf("stop")
	for _, in := range o.Inputs {
		r, c, err := vert.Open(in)
		if err != nil {
			return pos, err
		}
		err = r.Docs(o.Vert, func(d *vert.Doc) error {
			if o.MaxPositions > 0 && pos >= o.MaxPositions {
				return stop
			}
			pos += d.Tokens
			return fn(d)
		})
		c.Close()
		if err == stop {
			return pos, nil
		}
		if err != nil {
			return pos, fmt.Errorf("%s: %w", in, err)
		}
	}
	return pos, nil
}

// Prep converts vertical files into a data directory: it trains the BPE
// tokenizer (pass 1) and writes the encoded token shards (pass 2).
func Prep(o PrepOptions) error {
	if o.ValEvery <= 0 {
		o.ValEvery = 100
	}
	if o.MinPairCount <= 0 {
		o.MinPairCount = 2
	}
	if err := os.MkdirAll(o.OutDir, 0o755); err != nil {
		return err
	}

	// Pass 1: pre-token counts and lemma forms.
	o.logf("pass 1: counting words...\n")
	counts := bpe.Counter{}
	forms := map[string]map[string]int{}
	ndocs, seen := 0, 0
	pos, err := eachDoc(&o, func(d *vert.Doc) error {
		counts.Add(d.Text)
		for _, p := range d.Pairs {
			l := strings.ToLower(p[0])
			m := forms[l]
			if m == nil {
				m = map[string]int{}
				forms[l] = m
			}
			m[bpe.Normalize(p[1])]++
		}
		ndocs++
		seen += d.Tokens
		if ndocs%10000 == 0 {
			o.logf("  %d docs, %d positions, %d distinct pre-tokens\n", ndocs, seen, len(counts))
		}
		return nil
	})
	if err != nil {
		return err
	}
	o.logf("  %d docs, %d corpus positions, %d distinct pre-tokens\n", ndocs, pos, len(counts))
	if len(forms) > 0 {
		if err := WriteForms(filepath.Join(o.OutDir, FormsFile), forms, 2); err != nil {
			return err
		}
	}
	forms = nil

	o.logf("training BPE (vocab %d)...\n", o.VocabSize)
	tok := bpe.Train(counts, o.VocabSize, []string{bpe.DocToken}, o.MinPairCount, func(done, total int) {
		if done%500 == 0 {
			o.logf("  %d/%d merges\n", done, total)
		}
	})
	counts = nil
	if err := tok.Save(filepath.Join(o.OutDir, TokenizerFile)); err != nil {
		return err
	}
	o.logf("  vocab size %d\n", tok.VocabSize())

	// Pass 2: encode.
	o.logf("pass 2: encoding...\n")
	train, err := CreateTokens(filepath.Join(o.OutDir, TrainFile))
	if err != nil {
		return err
	}
	val, err := CreateTokens(filepath.Join(o.OutDir, ValFile))
	if err != nil {
		return err
	}
	df, err := os.Create(filepath.Join(o.OutDir, DocsFile))
	if err != nil {
		return err
	}
	dw := bufio.NewWriter(df)
	enc := json.NewEncoder(dw)
	docTok := tok.Special(bpe.DocToken)
	i := 0
	_, err = eachDoc(&o, func(d *vert.Doc) error {
		ids := append([]int32{docTok}, tok.Encode(d.Text)...)
		w, split := train, "train"
		if i%o.ValEvery == o.ValEvery-1 {
			w, split = val, "val"
		}
		i++
		if err := enc.Encode(DocEntry{Split: split, Off: w.Len(), Len: len(ids), Attrs: d.Attrs}); err != nil {
			return err
		}
		if i%10000 == 0 {
			o.logf("  %d docs, %d train tokens\n", i, train.Len())
		}
		return w.Write(ids)
	})
	if err != nil {
		return err
	}
	if err := dw.Flush(); err != nil {
		return err
	}
	if err := df.Close(); err != nil {
		return err
	}
	ntrain, nval := train.Len(), val.Len()
	if err := train.Close(); err != nil {
		return err
	}
	if err := val.Close(); err != nil {
		return err
	}
	if nval == 0 && ntrain > 0 {
		// Too few documents for a document-level split: move the last 2% of
		// the training tokens into the validation file.
		nval, ntrain, err = splitTail(o.OutDir, ntrain, 0.02)
		if err != nil {
			return err
		}
	}
	meta := Meta{Source: o.Inputs, VocabSize: tok.VocabSize(), TrainTokens: ntrain, ValTokens: nval, Docs: i, CorpusPos: pos}
	b, _ := json.MarshalIndent(meta, "", "  ")
	o.logf("done: %d train tokens, %d val tokens (%.2f tokens per corpus position)\n",
		ntrain, nval, float64(ntrain+nval)/float64(max(pos, 1)))
	return os.WriteFile(filepath.Join(o.OutDir, MetaFile), b, 0o644)
}

func splitTail(dir string, ntrain int, frac float64) (nval, nrest int, err error) {
	toks, err := ReadTokens(filepath.Join(dir, TrainFile))
	if err != nil {
		return 0, 0, err
	}
	cut := ntrain - int(float64(ntrain)*frac)
	write := func(name string, t []uint16) error {
		w, err := CreateTokens(filepath.Join(dir, name))
		if err != nil {
			return err
		}
		ids := make([]int32, len(t))
		for i, v := range t {
			ids[i] = int32(v)
		}
		if err := w.Write(ids); err != nil {
			return err
		}
		return w.Close()
	}
	if err := write(TrainFile, toks[:cut]); err != nil {
		return 0, 0, err
	}
	if err := write(ValFile, toks[cut:]); err != nil {
		return 0, 0, err
	}
	return ntrain - cut, cut, nil
}
