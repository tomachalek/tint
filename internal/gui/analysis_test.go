package gui

import (
	"math"
	"testing"

	"tint/internal/bpe"
	"tint/internal/model"
)

func TestAnalyze(t *testing.T) {
	c := bpe.Counter{}
	c.Add("Nové auto jezdí po silnici. Smutný řidič pláče.")
	tok := bpe.Train(c, 300, []string{bpe.DocToken}, 1, nil)
	m, err := model.New(model.Config{Vocab: tok.VocabSize(), Dim: 16, Layers: 2, Heads: 2, Ctx: 8, FFN: 32}, 1)
	if err != nil {
		t.Fatal(err)
	}
	toks := append([]int32{tok.Special(bpe.DocToken)}, tok.Encode("Nové auto jezdí po silnici. Smutný řidič pláče. Nové auto")...)
	an := analyze(m, tok, toks)
	if an.T != 8 || len(an.Tokens) != 8 { // windowed to ctx
		t.Fatalf("T = %d", an.T)
	}
	for l := 0; l < an.L; l++ {
		for h := 0; h < an.H; h++ {
			for q := 0; q < an.T; q++ {
				var s float32
				for k := 0; k < an.T; k++ {
					s += an.Att[l][h][q*an.T+k]
				}
				if math.Abs(float64(s-1)) > 1e-4 {
					t.Fatalf("attention row sum %v", s)
				}
			}
		}
	}
	// the logit lens at the last layer is the model's real output
	for q := 0; q < an.T; q++ {
		if an.Lens[an.L][q][0].ID != an.Top[q][0].ID {
			t.Fatalf("lens/output mismatch at %d", q)
		}
	}
	if len(an.MLP) != 2 || len(an.MLP[0]) != 8*32 || len(an.ResidNorm) != 3 {
		t.Fatal("bad shapes")
	}
	if s := TokenDisplay(tok, tok.Encode(" a\n")[0]); s != "·a" && s != "·" {
		t.Errorf("display %q", s)
	}
}
