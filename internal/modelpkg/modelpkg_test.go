package modelpkg

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/steer"
)

// fixture writes a tiny checkpoint and its data directory (tokenizer,
// forms) and a steering vector into dir.
func fixture(t *testing.T, dir string) (ckpt string, tok *bpe.Tokenizer, m *model.Model) {
	t.Helper()
	counts := bpe.Counter{}
	counts.Add("stroj tiše bdí a o lásce sní, elektronka v noci má tisíce moci")
	tok = bpe.Train(counts, 300, []string{bpe.DocToken}, 1, nil)
	dataDir := filepath.Join(dir, "data")
	os.MkdirAll(dataDir, 0o755)
	if err := tok.Save(filepath.Join(dataDir, data.TokenizerFile)); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dataDir, data.FormsFile), []byte("stroj\tstroj\t3\nstroj\tstroje\t2\n"), 0o644)
	cfg := model.Config{Vocab: tok.VocabSize(), Dim: 16, Layers: 2, Heads: 2, Ctx: 16, FFN: 32}
	m, err := model.New(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	ckpt = filepath.Join(dir, "m.ckpt")
	opt := model.NewAdamW(m.P) // a training checkpoint carries optimizer state
	if err := model.Save(ckpt, model.Checkpoint{Config: cfg, Step: 42, TokHash: tok.Hash(), DataDir: dataDir}, m.P, opt); err != nil {
		t.Fatal(err)
	}
	v := steer.Vector{Name: "cyber", Layer: 1, Vec: make([]float32, cfg.Dim)}
	v.Vec[0] = 1
	if err := v.Save(filepath.Join(dir, "cyber.json")); err != nil {
		t.Fatal(err)
	}
	return ckpt, tok, m
}

func pack(t *testing.T, ckpt, out string, edit func(*Contents)) *Package {
	t.Helper()
	l, err := Load(ckpt, "")
	if err != nil {
		t.Fatal(err)
	}
	c, err := l.Contents()
	if err != nil {
		t.Fatal(err)
	}
	if edit != nil {
		edit(&c)
	}
	if err := Write(out, c); err != nil {
		t.Fatal(err)
	}
	p, err := Open(out)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestRoundTrip(t *testing.T) {
	dir := t.TempDir()
	ckpt, tok, m := fixture(t, dir)
	vec, _ := os.ReadFile(filepath.Join(dir, "cyber.json"))
	four := 4
	out := filepath.Join(dir, "m.tint")
	p := pack(t, ckpt, out, func(c *Contents) {
		c.Manifest.Name = "test"
		c.Manifest.Prompts = []string{"Stroj\n"}
		c.Manifest.Defaults.NoRepeat = &four
		c.Manifest.Steer = []SteerInfo{{Name: "cyber", Alpha: 0.5}}
		c.Steer["cyber"] = vec
	})
	if IsPackage(ckpt) || !IsPackage(out) {
		t.Fatal("IsPackage cannot tell a checkpoint from a package")
	}
	if err := p.Verify(); err != nil {
		t.Fatal(err)
	}
	ckStat, _ := os.Stat(ckpt)
	pkgStat, _ := os.Stat(out)
	if pkgStat.Size() >= ckStat.Size() {
		t.Errorf("package (%d bytes) should be smaller than the training checkpoint (%d bytes)", pkgStat.Size(), ckStat.Size())
	}

	// everything comes back, and no data directory is needed
	os.RemoveAll(filepath.Join(dir, "data"))
	l, err := Load(out, "")
	if err != nil {
		t.Fatal(err)
	}
	if l.Tok.Hash() != tok.Hash() || l.Ckpt.Step != 42 || l.Ckpt.DataDir != "" || l.DataDir != "" {
		t.Errorf("loaded tokenizer/step/data dir differ: %d %q %q", l.Ckpt.Step, l.Ckpt.DataDir, l.DataDir)
	}
	for i, x := range m.P.All {
		if l.Model.P.All[i] != x {
			t.Fatalf("weight %d differs", i)
		}
	}
	if l.Pkg.Manifest.Params != len(m.P.All) || l.Pkg.Manifest.Name != "test" || l.Pkg.Manifest.Prompts[0] != "Stroj\n" {
		t.Errorf("manifest %+v", l.Pkg.Manifest)
	}
	v, alpha, err := l.Steer("cyber")
	if err != nil || v.Layer != 1 || alpha != 0.5 {
		t.Errorf("packaged vector: %v %v %v", v, alpha, err)
	}
	if _, _, err := l.Steer("nonexistent"); err == nil || !strings.Contains(err.Error(), "cyber") {
		t.Errorf("unknown vector should list the available ones: %v", err)
	}
	c, err := l.Corpus()
	if err != nil || len(c.ExpandWords([]string{"stroj"})) < 2 {
		t.Errorf("forms from the package: %v", err)
	}
	so := model.DefaultSampleOpts()
	l.SampleDefaults(&so, func(f string) bool { return false })
	if so.NoRepeatNgram != 4 {
		t.Errorf("packaged default not applied: %+v", so)
	}
	so.NoRepeatNgram = 0
	l.SampleDefaults(&so, func(f string) bool { return f == "no-repeat" })
	if so.NoRepeatNgram != 0 {
		t.Error("a flag given on the command line must win over the package")
	}
	if _, err := l.Corpus(); err != nil {
		t.Error(err)
	}

	// deriving a new package keeps everything and replaces the weights
	l.Model.P.All[0] += 1
	out2 := filepath.Join(dir, "m2.tint")
	if err := SaveModel(out2, l, l.Ckpt, l.Model.P); err != nil {
		t.Fatal(err)
	}
	l2, err := Load(out2, "")
	if err != nil {
		t.Fatal(err)
	}
	if l2.Model.P.All[0] != l.Model.P.All[0] || len(l2.Pkg.Manifest.Steer) != 1 ||
		*l2.Pkg.Manifest.Defaults.NoRepeat != 4 || !l2.Pkg.Has(FormsFile) {
		t.Errorf("derived package lost something: %+v", l2.Pkg.Manifest)
	}
}

func TestDamageAndMismatch(t *testing.T) {
	dir := t.TempDir()
	ckpt, _, _ := fixture(t, dir)
	out := filepath.Join(dir, "m.tint")
	pack(t, ckpt, out, nil)

	// flip a byte in the weights
	b, _ := os.ReadFile(out)
	b[len(b)-2048] ^= 0xff
	bad := filepath.Join(dir, "bad.tint")
	os.WriteFile(bad, b, 0o644)
	p, err := Open(bad)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Verify(); err == nil {
		t.Error("Verify did not notice a damaged member")
	}

	// a data directory with another tokenizer is rejected
	counts := bpe.Counter{}
	counts.Add("úplně jiný text s jinými slovy")
	other := bpe.Train(counts, 280, []string{bpe.DocToken}, 1, nil)
	od := filepath.Join(dir, "other")
	os.MkdirAll(od, 0o755)
	other.Save(filepath.Join(od, data.TokenizerFile))
	if _, err := Load(out, od); err == nil {
		t.Error("a mismatching -data tokenizer was accepted")
	}

	// a vector that does not fit the model is refused
	l, _ := Load(ckpt, "")
	c, _ := l.Contents()
	vb, _ := json.Marshal(steer.Vector{Name: "x", Layer: 0, Vec: make([]float32, 7)})
	c.Steer["x"] = vb
	if err := Write(filepath.Join(dir, "x.tint"), c); err == nil {
		t.Error("a steering vector of the wrong size was accepted")
	}

	// a plain checkpoint is not a package
	if _, err := Open(ckpt); err == nil {
		t.Error("Open accepted a plain checkpoint")
	}
	_, err = (&Package{Path: out}).ReadFile("nothing")
	if !errors.Is(err, ErrNoMember) {
		t.Errorf("missing member: %v", err)
	}
}
