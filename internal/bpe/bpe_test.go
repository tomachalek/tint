package bpe

import (
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"
)

const text = `Nové auto, které jsem koupil včera, je červené. Auta jezdí po silnici a řidič
se smutně dívá z okna. Smutný den, smutné ráno; 12345 aut a 7 motorů!
aaaa abab ababab bbb aaa — „uvozovky“ a  dvě   mezery.
Žluťoučký kůň úpěl ďábelské ódy.`

func TestPreTokenize(t *testing.T) {
	var parts []string
	PreTokenize("Ahoj, světe 12345!\n\n  dvě  x", func(s string) { parts = append(parts, s) })
	want := []string{"Ahoj", ",", " světe", " 123", "45", "!", "\n\n", " ", " dvě", " ", " x"}
	if !reflect.DeepEqual(parts, want) {
		t.Fatalf("got %q\nwant %q", parts, want)
	}
	// Pre-tokens must always concatenate back to the input.
	r := rand.New(rand.NewPCG(1, 1))
	alphabet := []rune("ab čž,.!  \n\t12")
	for n := 0; n < 1000; n++ {
		var sb strings.Builder
		for i := 0; i < r.IntN(30); i++ {
			sb.WriteRune(alphabet[r.IntN(len(alphabet))])
		}
		var out strings.Builder
		PreTokenize(sb.String(), func(s string) { out.WriteString(s) })
		if out.String() != sb.String() {
			t.Fatalf("roundtrip %q -> %q", sb.String(), out.String())
		}
	}
}

// naiveTrain recounts all pairs after every merge.
func naiveTrain(counts Counter, nMerges int) [][2]int32 {
	type w struct {
		s []int32
		c int64
	}
	var words []w
	for k, c := range counts {
		s := make([]int32, len(k))
		for i := 0; i < len(k); i++ {
			s[i] = int32(k[i])
		}
		words = append(words, w{s, c})
	}
	var merges [][2]int32
	for len(merges) < nMerges {
		pc := map[uint64]int64{}
		for _, x := range words {
			for i := 0; i+1 < len(x.s); i++ {
				pc[pairKey(x.s[i], x.s[i+1])] += x.c
			}
		}
		var best uint64
		var bc int64
		for k, c := range pc {
			if c > bc || (c == bc && k < best) {
				best, bc = k, c
			}
		}
		if bc == 0 {
			break
		}
		a, b := int32(best>>32), int32(uint32(best))
		z := int32(256 + len(merges))
		merges = append(merges, [2]int32{a, b})
		for wi := range words {
			s := words[wi].s
			var out []int32
			for i := 0; i < len(s); i++ {
				if i+1 < len(s) && s[i] == a && s[i+1] == b {
					out = append(out, z)
					i++
				} else {
					out = append(out, s[i])
				}
			}
			words[wi].s = out
		}
	}
	return merges
}

func TestTrainMatchesNaive(t *testing.T) {
	c := Counter{}
	c.Add(text)
	c.Add(strings.Repeat("abababab aaaaa babab ", 3))
	tok := Train(c, 256+150+1, []string{DocToken}, 1, nil)
	want := naiveTrain(c, 150)
	if len(tok.Merges) != len(want) {
		t.Fatalf("merges: got %d want %d", len(tok.Merges), len(want))
	}
	for i := range want {
		if tok.Merges[i] != want[i] {
			t.Fatalf("merge %d: got %v want %v", i, tok.Merges[i], want[i])
		}
	}
}

func TestEncodeDecode(t *testing.T) {
	c := Counter{}
	c.Add(text)
	tok := Train(c, 400, []string{DocToken}, 1, nil)
	for _, s := range []string{text, "úplně nová slova 😀 xyz", DocToken + "Ahoj" + DocToken + " světe"} {
		ids := tok.Encode(s)
		if got := tok.Decode(ids); got != s {
			t.Fatalf("roundtrip: %q -> %q", s, got)
		}
	}
	ids := tok.Encode(DocToken + "auto")
	if ids[0] != tok.Special(DocToken) || !tok.IsSpecial(ids[0]) {
		t.Fatalf("special not recognised: %v", ids)
	}
	if len(tok.Encode(text)) >= len(text)/2 {
		t.Errorf("poor compression: %d tokens for %d bytes", len(tok.Encode(text)), len(text))
	}
}
