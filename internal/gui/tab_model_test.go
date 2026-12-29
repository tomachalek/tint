package gui

import (
	"encoding/json"
	"image"
	"os"
	"path/filepath"
	"testing"
	"time"

	"gioui.org/f32"
	"gioui.org/io/input"
	"gioui.org/io/pointer"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/unit"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/modelpkg"
	"tint/internal/steer"
)

// writePackage creates a tiny package with one steering vector.
func writePackage(t *testing.T, path string, layers, heads int, prompt string) {
	t.Helper()
	c := bpe.Counter{}
	c.Add("Nové auto jezdí po silnici. Smutný řidič pláče.")
	tok := bpe.Train(c, 280+layers, []string{bpe.DocToken}, 1, nil)
	cfg := model.Config{Vocab: tok.VocabSize(), Dim: 8 * heads, Layers: layers, Heads: heads, Ctx: 16, FFN: 32}
	m, err := model.New(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	tokFile := filepath.Join(t.TempDir(), data.TokenizerFile)
	if err := tok.Save(tokFile); err != nil {
		t.Fatal(err)
	}
	tokJSON, err := os.ReadFile(tokFile)
	if err != nil {
		t.Fatal(err)
	}
	v, _ := json.Marshal(steer.Vector{Name: "v", Layer: 0, Vec: make([]float32, cfg.Dim)})
	err = modelpkg.Write(path, modelpkg.Contents{
		Manifest: modelpkg.Manifest{Name: filepath.Base(path), Prompts: []string{prompt},
			Steer: []modelpkg.SteerInfo{{Name: "v", Alpha: 2}}},
		Ckpt: model.Checkpoint{Config: cfg, TokHash: tok.Hash()}, Params: m.P,
		Tokenizer: tokJSON, Steer: map[string][]byte{"v": v}})
	if err != nil {
		t.Fatal(err)
	}
}

func TestSwitchModels(t *testing.T) {
	dir := t.TempDir()
	big, small := filepath.Join(dir, "big.tint"), filepath.Join(dir, "small.tint")
	writePackage(t, big, 3, 4, "Nové auto")
	writePackage(t, small, 1, 2, "Smutný řidič")
	os.WriteFile(filepath.Join(dir, "broken.tint"), []byte("nonsense"), 0o644)
	os.WriteFile(filepath.Join(dir, "other.txt"), nil, 0o644)
	os.Mkdir(filepath.Join(dir, "sub"), 0o755)

	a := &App{}
	if err := a.load(); err != nil {
		t.Fatal(err)
	}
	var ops op.Ops
	var router input.Router
	frame := func() {
		ops.Reset()
		a.layout(layout.Context{Ops: &ops, Metric: unit.Metric{PxPerDp: 1, PxPerSp: 1},
			Constraints: layout.Exact(image.Pt(1200, 900)), Now: time.Now(), Source: router.Source()})
		router.Frame(&ops)
	}
	allTabs := func() {
		t.Helper()
		for a.an == nil {
			a.handle(<-a.wk.out)
		}
		for a.tab = 0; a.tab < numTabs; a.tab++ {
			frame()
		}
		a.tab = tabModel
	}
	load := func(path string) {
		t.Helper()
		a.mod.load(path)
		for end := time.Now().Add(10 * time.Second); a.mod.loading != ""; time.Sleep(time.Millisecond) {
			if time.Now().After(end) {
				t.Fatal("timeout")
			}
			a.mod.poll()
		}
	}

	// no model: only the Model tab works
	a.tab = tabSteer
	frame()
	if a.tab != tabModel || a.base != nil {
		t.Fatal("without a model the Model tab must be shown")
	}
	a.mod.open(dir)
	var names []string
	for _, e := range a.mod.entries {
		names = append(names, e.name)
	}
	if len(names) != 4 || names[0] != "sub" || names[1] != "big.tint" {
		t.Fatalf("entries %q", names)
	}
	frame()

	load(filepath.Join(dir, "broken.tint"))
	if a.base != nil || !a.mod.msgIsError {
		t.Fatal("a broken file must be reported")
	}

	// double-click the second row (big.tint) of the list
	frame()
	for i := 0; i < 2; i++ {
		for _, k := range []pointer.Kind{pointer.Press, pointer.Release} {
			router.Queue(pointer.Event{Kind: k, Source: pointer.Mouse, Buttons: pointer.ButtonPrimary, Position: f32.Pt(60, 165)})
			frame()
		}
	}
	if a.mod.loading != big {
		t.Fatalf("double click: loading %q, selected %q", a.mod.loading, a.mod.sel)
	}
	load(big) // already loading; waits for it
	if a.base == nil || a.cfg.Layers != 3 || a.editor.Text() != "Nové auto" || len(a.str.items) != 1 {
		t.Fatalf("big model not applied: %s", a.mod.msg)
	}
	allTabs()

	// switch while text is being generated, with selections that do not
	// exist in the smaller model
	a.att.layer, a.att.head, a.neur.sel, a.selTok = 2, 3, [2]int{2, 5}, 3
	a.startGen(200)
	oldStop := a.stopGen
	load(small)
	if a.cfg.Layers != 1 || a.editor.Text() != "Smutný řidič" || a.generating || !oldStop.Load() {
		t.Fatalf("small model not applied: %s", a.mod.msg)
	}
	allTabs()
	if a.an.L != 1 || a.an.H != 2 {
		t.Fatal("analysis of the wrong model")
	}

	// a failed load keeps the model; the user's own text survives a switch
	load(filepath.Join(dir, "missing.tint"))
	if a.cfg.Layers != 1 || !a.mod.msgIsError {
		t.Fatal("a failed load must keep the current model")
	}
	a.editor.SetText("po silnici")
	load(big)
	if a.editor.Text() != "po silnici" || a.cfg.Layers != 3 {
		t.Fatalf("text %q", a.editor.Text())
	}
	allTabs()

	// unsaved RL weights need a second request, running jobs block loading
	a.str.unsaved = true
	load(small)
	if a.cfg.Layers != 3 {
		t.Fatal("unsaved weights were dropped without a warning")
	}
	a.trn.alive = true
	load(small)
	if a.cfg.Layers != 3 {
		t.Fatal("the model was replaced during training")
	}
	a.trn.alive = false
	load(small)
	if a.cfg.Layers != 1 {
		t.Fatalf("not loaded after the confirmation: %s", a.mod.msg)
	}
	allTabs()
}
