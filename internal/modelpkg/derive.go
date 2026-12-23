package modelpkg

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"tint/internal/data"
	"tint/internal/model"
)

// Contents gathers everything for a new package from a loaded model: a
// package is copied member by member; for a checkpoint, the tokenizer and
// the word forms come from its data directory.
func (l *Loaded) Contents() (Contents, error) {
	c := Contents{Ckpt: l.Ckpt, Params: l.Model.P, Steer: map[string][]byte{}}
	if l.Pkg != nil {
		var err error
		c.Manifest = l.Pkg.Manifest
		c.Manifest.Created = ""
		if c.Tokenizer, err = l.Pkg.ReadFile(TokenizerFile); err != nil {
			return c, err
		}
		if c.Forms, err = l.Pkg.FormsTSV(); err != nil {
			return c, err
		}
		if c.Steer, err = l.Pkg.SteerJSON(); err != nil {
			return c, err
		}
		if l.Pkg.Has(ReadmeFile) {
			if c.Readme, err = l.Pkg.ReadFile(ReadmeFile); err != nil {
				return c, err
			}
		}
		return c, nil
	}
	if l.DataDir == "" {
		return c, ErrNoCorpus
	}
	var err error
	if c.Tokenizer, err = os.ReadFile(filepath.Join(l.DataDir, data.TokenizerFile)); err != nil {
		return c, err
	}
	c.Forms, err = os.ReadFile(filepath.Join(l.DataDir, data.FormsFile))
	if errors.Is(err, os.ErrNotExist) {
		c.Forms, err = nil, nil
	}
	return c, err
}

// SaveModel saves trained weights in the format given by the extension of
// path: a package (".tint") derived from l, keeping its tokenizer, forms,
// steering vectors and settings, or a plain checkpoint.
func SaveModel(path string, l *Loaded, ck model.Checkpoint, p *model.Params) error {
	if strings.HasSuffix(path, Ext) {
		c, err := l.Contents()
		if err != nil {
			return fmt.Errorf("saving %s: %w", path, err)
		}
		c.Ckpt, c.Params = ck, p
		c.Manifest.Created = time.Now().UTC().Format(time.RFC3339)
		if l.Pkg != nil {
			c.Manifest.Source = filepath.Base(l.Pkg.Path) // derived from that package
		}
		return Write(path, c)
	}
	if ck.DataDir == "" {
		ck.DataDir = l.DataDir // empty for a package without -data: give -data when using the checkpoint
	}
	return model.Save(path, ck, p, nil)
}
