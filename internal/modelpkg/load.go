package modelpkg

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/steer"
)

// Loaded is a model ready to run, from a checkpoint or a package.
type Loaded struct {
	Model *model.Model
	Tok   *bpe.Tokenizer
	Ckpt  model.Checkpoint
	Pkg   *Package // nil for a plain checkpoint
	// DataDir is the prepared data directory (corpus, forms); for packages
	// it is only set when given explicitly, as packages do not need one.
	DataDir string
}

// Load opens a checkpoint or a package. dataDir overrides the data
// directory recorded in a checkpoint; for a package it is optional and
// only used for corpus-based work (it must have the same tokenizer).
func Load(path, dataDir string) (*Loaded, error) {
	if IsPackage(path) {
		pkg, err := Open(path)
		if err != nil {
			return nil, err
		}
		ck, p, err := pkg.Model()
		if err != nil {
			return nil, fmt.Errorf("modelpkg: %s: %w", path, err)
		}
		tok, err := pkg.Tokenizer()
		if err != nil {
			return nil, fmt.Errorf("modelpkg: %s: %w", path, err)
		}
		if dataDir != "" {
			dt, err := bpe.Load(filepath.Join(dataDir, data.TokenizerFile))
			if err != nil {
				return nil, err
			}
			if dt.Hash() != tok.Hash() {
				return nil, fmt.Errorf("the data in %s was prepared with a different tokenizer than the model in %s", dataDir, path)
			}
		}
		return &Loaded{Model: model.FromParams(ck.Config, p), Tok: tok, Ckpt: ck, Pkg: pkg, DataDir: dataDir}, nil
	}
	ck, p, _, err := model.Load(path)
	if err != nil {
		return nil, err
	}
	if dataDir == "" {
		dataDir = ck.DataDir
	}
	tok, err := bpe.Load(filepath.Join(dataDir, data.TokenizerFile))
	if err != nil {
		return nil, err
	}
	if ck.TokHash != "" && ck.TokHash != tok.Hash() {
		return nil, fmt.Errorf("tokenizer in %s does not match the checkpoint", dataDir)
	}
	return &Loaded{Model: model.FromParams(ck.Config, p), Tok: tok, Ckpt: ck, DataDir: dataDir}, nil
}

// LoadParams reads just the weights of a checkpoint or package (e.g. to
// fine-tune from it).
func LoadParams(path string) (model.Checkpoint, *model.Params, error) {
	if IsPackage(path) {
		pkg, err := Open(path)
		if err != nil {
			return model.Checkpoint{}, nil, err
		}
		return pkg.Model()
	}
	ck, p, _, err := model.Load(path)
	return ck, p, err
}

// Steer resolves a steering vector: an existing file, or the name of a
// vector in the package. The second result is the recommended strength
// (0 if unknown).
func (l *Loaded) Steer(spec string) (*steer.Vector, float32, error) {
	if _, err := os.Stat(spec); err == nil || l.Pkg == nil {
		v, err := steer.LoadVector(spec)
		return v, 0, err
	}
	v, err := l.Pkg.SteerVector(spec)
	if err != nil {
		return nil, 0, err
	}
	info, _ := l.Pkg.SteerInfo(spec)
	return v, info.Alpha, nil
}

// ErrNoCorpus means the operation needs the prepared training data.
var ErrNoCorpus = errors.New("this needs the prepared data directory (give -data DIR)")

// Corpus returns the corpus for steering and RL: the full one if a data
// directory is known, otherwise just the packaged word forms (enough to
// expand RL dictionaries; RL then needs prompts).
func (l *Loaded) Corpus() (*steer.Corpus, error) {
	if l.DataDir != "" {
		return steer.LoadCorpus(l.DataDir, l.Tok)
	}
	if l.Pkg != nil {
		forms, err := l.Pkg.Forms()
		if err != nil && !errors.Is(err, ErrNoMember) {
			return nil, err
		}
		return &steer.Corpus{Tok: l.Tok, Forms: forms}, nil
	}
	return nil, ErrNoCorpus
}

// Name is a short name for messages.
func (l *Loaded) Name(path string) string {
	if l.Pkg != nil && l.Pkg.Manifest.Name != "" {
		return l.Pkg.Manifest.Name
	}
	return filepath.Base(path)
}

// SampleDefaults applies the package's recommended settings to o for every
// field whose flag was not given (set reports whether a flag was given).
func (l *Loaded) SampleDefaults(o *model.SampleOpts, set func(flag string) bool) {
	if l.Pkg == nil {
		return
	}
	d := l.Pkg.Manifest.Defaults
	if d.Temperature != nil && !set("t") {
		o.Temperature = *d.Temperature
	}
	if d.TopK != nil && !set("k") {
		o.TopK = *d.TopK
	}
	if d.RepeatPenalty != nil && !set("rep") {
		o.RepeatPenalty = *d.RepeatPenalty
	}
	if d.NoRepeat != nil && !set("no-repeat") {
		o.NoRepeatNgram = *d.NoRepeat
	}
}
