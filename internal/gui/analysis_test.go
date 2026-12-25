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

// The Q/K/V panel repeats the attention calculation; it must agree with what
// the model really computed.
func TestQKVRows(t *testing.T) {
	const T, C, H = 8, 16, 2
	c := bpe.Counter{}
	c.Add("Nové auto jezdí po silnici. Smutný řidič pláče.")
	tok := bpe.Train(c, 300, []string{bpe.DocToken}, 1, nil)
	m, err := model.New(model.Config{Vocab: tok.VocabSize(), Dim: C, Layers: 2, Heads: H, Ctx: T, FFN: 32}, 1)
	if err != nil {
		t.Fatal(err)
	}
	// fresh weights give almost uniform attention; make it uneven
	for l := range m.P.Layers {
		for i := range m.P.Layers[l].QKVW.Data {
			m.P.Layers[l].QKVW.Data[i] *= 30
		}
	}
	toks := tok.Encode("Nové auto jezdí po silnici. Smutný řidič pláče.")
	near := func(a, b float32) bool { return math.Abs(float64(a-b)) <= 1e-4*(1+math.Abs(float64(b))) }

	an := analyze(m, tok, toks)
	for l := 0; l < an.L; l++ {
		for h := 0; h < H; h++ {
			for q := 0; q < an.T; q++ {
				rows, outNorm := an.qkvRows(l, h, q)
				if len(rows) != q+1 {
					t.Fatalf("%d rows for position %d", len(rows), q)
				}
				for k, r := range rows {
					if want := an.Att[l][h][q*an.T+k]; r.Pos != k || !near(r.Weight, want) {
						t.Fatalf("L%d H%d q%d k%d: weight %v, want %v", l, h, q, k, r.Weight, want)
					}
				}
				hs := C / H
				if want := l2norm(m.Acts.Layers[l].Atty[q*C+h*hs : q*C+h*hs+hs]); !near(outNorm, want) {
					t.Fatalf("L%d H%d q%d: output length %v, want %v", l, h, q, outNorm, want)
				}
			}
		}
	}

	// a disabled head still shows what it would do
	want, _ := an.qkvRows(0, 1, an.T-1)
	m.HeadMask = [][]bool{{false, true}, {false, false}}
	got, _ := analyze(m, tok, toks).qkvRows(0, 1, an.T-1)
	for k := range want {
		if !near(got[k].Weight, want[k].Weight) {
			t.Fatalf("disabled head, k%d: weight %v, want %v", k, got[k].Weight, want[k].Weight)
		}
	}
}
