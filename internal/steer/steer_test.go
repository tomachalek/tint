package steer

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/train"
	"tint/internal/vert"
)

// writeVert creates a tiny two-genre corpus.
func writeVert(t *testing.T, path string) {
	var sb strings.Builder
	cars := []string{"auto", "motor", "řidič", "garáž"}
	sad := []string{"slzy", "smutek", "pláč", "žal"}
	for d := 0; d < 60; d++ {
		g, words := "auto", cars
		if d%2 == 1 {
			g, words = "smutek", sad
		}
		fmt.Fprintf(&sb, "<doc id=\"%d\" genre=\"%s\">\n<p>\n", d, g)
		for s := 0; s < 8; s++ {
			sb.WriteString("<s>\nTo\tten\nje\tbýt\n")
			w := words[(d+s)%len(words)]
			fmt.Fprintf(&sb, "%s\t%s\n<g/>\n.\t.\n</s>\n", w, w)
		}
		sb.WriteString("</p>\n</doc>\n")
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestPipeline(t *testing.T) {
	dir := t.TempDir()
	vf := filepath.Join(dir, "c.vert")
	writeVert(t, vf)
	dd := filepath.Join(dir, "data")
	if err := data.Prep(data.PrepOptions{Inputs: []string{vf}, OutDir: dd, VocabSize: 300, Vert: vert.DefaultOptions(), ValEvery: 10}); err != nil {
		t.Fatal(err)
	}
	meta, err := data.ReadMeta(dd)
	if err != nil || meta.Docs != 60 || meta.ValTokens == 0 {
		t.Fatalf("meta %+v err %v", meta, err)
	}
	ckpt := filepath.Join(dir, "m.ckpt")
	tr, err := train.New(train.Options{DataDir: dd, Checkpoint: ckpt, Model: model.Config{Dim: 32, Layers: 2, Heads: 2, Ctx: 32, FFN: 64},
		Batch: 8, Steps: 150, LR: 3e-3, EvalEvery: 50, SampleEvery: 1000, SaveEvery: 1000})
	if err != nil {
		t.Fatal(err)
	}
	var first, last float32
	if err := tr.Run(context.Background(), func(m train.Metrics) {
		if m.Step == 1 {
			first = m.Loss
		}
		last = m.Loss
	}); err != nil {
		t.Fatal(err)
	}
	if last > first*0.5 {
		t.Fatalf("loss did not drop: %.3f -> %.3f", first, last)
	}
	// subcorpus fine-tuning only sees one genre
	ft, err := train.New(train.Options{DataDir: dd, InitFrom: ckpt, Filter: "genre=smutek", Batch: 4, Steps: 5})
	if err != nil {
		t.Fatal(err)
	}
	if err := ft.Run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	m := tr.Snapshot()
	c, err := LoadCorpus(dd, tr.Tok)
	if err != nil {
		t.Fatal(err)
	}
	if forms := c.ExpandWords([]string{"auto"}); len(forms) < 2 {
		t.Errorf("forms of auto: %v", forms)
	}
	for _, spec := range []string{"filter:genre=auto", "words:řidič,motor", "random"} {
		a, err := ParseSetSpec(spec)
		if err != nil {
			t.Fatal(err)
		}
		v, err := Compute(m, c, a, SetSpec{Filter: "genre=smutek"}, 1, 8, 1)
		if err != nil {
			t.Fatalf("%s: %v", spec, err)
		}
		if len(v.Vec) != 32 || (spec != "random" && v.Norm() == 0) {
			t.Fatalf("%s: bad vector norm %v", spec, v.Norm())
		}
		p := filepath.Join(dir, "v.json")
		if err := v.Save(p); err != nil {
			t.Fatal(err)
		}
		if v2, err := LoadVector(p); err != nil || v2.Layer != 1 || len(v2.Vec) != 32 {
			t.Fatalf("vector roundtrip: %v", err)
		}
	}

	lex, err := ParseLexicon("auto 1, smutek -2", c)
	if err != nil {
		t.Fatal(err)
	}
	if r := lex.Reward("To je auto. Auto! Smutek."); r != -1 {
		t.Errorf("reward = %v, want -1 (distinct words counted once)", r)
	}
	rl, err := NewRL(m, tr.Tok, c, RLOptions{Batch: 4, GenLen: 8})
	if err != nil {
		t.Fatal(err)
	}
	rolls, err := rl.Rollouts()
	if err != nil {
		t.Fatal(err)
	}
	if len(rolls) != 4 || len(rolls[0].LogP) != 8 {
		t.Fatalf("rollouts: %d", len(rolls))
	}
	for _, r := range rolls {
		if r.KL() != 0 {
			t.Errorf("KL before any update should be 0, got %v", r.KL())
		}
	}
	rewards := []float32{1, 0, 0, -1}
	st, err := rl.Update(rolls, rewards)
	if err != nil {
		t.Fatal(err)
	}
	if st.GradNorm == 0 || st.Step != 1 {
		t.Fatalf("update stats %+v", st)
	}
	// after an update the policy differs from the reference
	if rolls, err = rl.Rollouts(); err != nil {
		t.Fatal(err)
	}
	var kl float32
	for _, r := range rolls {
		kl += r.KL()
	}
	if kl == 0 {
		t.Error("policy did not move")
	}
}
