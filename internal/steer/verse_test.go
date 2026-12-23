package steer

import "testing"

func TestRhymeScore(t *testing.T) {
	for _, c := range []struct {
		a, b string
		want float32
	}{
		{"noci", "moci", 1},
		{"stroj", "boj", 1},
		{"strojů", "robotů", 0.5}, // only the last vowel
		{"lásku", "básku", 1},
		{"hrad", "brat", 1},   // final d sounds like t
		{"myši", "tiši", 1},   // y sounds like i
		{"stroj", "stroj", 0}, // the same word
		{"stroje", "kola", 0},
		{"vlak", "drak", 1},
		{"vlak", "vlek", 0},
	} {
		if got := RhymeScore(c.a, c.b); got != c.want {
			t.Errorf("RhymeScore(%q, %q) = %v, want %v", c.a, c.b, got, c.want)
		}
	}
}

func TestRhyme(t *testing.T) {
	poem := "Elektronka v noci\nmá tisíce moci,\nstroj tiše bdí\na o lásce sní.\nnedokonč"
	if got := Rhyme(poem); got != 2.0/3 { // lines 2 and 4 rhyme, line 3 does not
		t.Errorf("Rhyme = %v, want 2/3", got)
	}
	if got := Rhyme("bez konce řádku noci moci"); got != 0 {
		t.Errorf("no complete lines: %v", got)
	}
}

func TestVerseForm(t *testing.T) {
	o := FormOptions{MinWords: 3, MaxWords: 9}
	verse := "Elektronka v noci\nmá tisíce moci,\nstroj tiše bdí\na o lásce sní.\n"
	if got := VerseForm(verse, o); got != 1 {
		t.Errorf("verse: %v, want 1", got)
	}
	prose := "Počítač byl včera večer v laboratoři spuštěn poprvé a technici sledovali, jak se na obrazovce objevují první výsledky výpočtu."
	if got := VerseForm(prose, o); got != -1 {
		t.Errorf("prose: %v, want -1", got)
	}
	repeated := "stroj tiše bdí v noci\nstroj tiše bdí v noci\nstroj tiše bdí v noci\n"
	if got := VerseForm(repeated, o); got >= 0 {
		t.Errorf("repeated lines: %v, want < 0", got)
	}
	if got := VerseForm("jen jeden řádek tady\n", o); got > 0.34 {
		t.Errorf("one line: %v, want <= 1/3", got)
	}
}

func TestRewardCombination(t *testing.T) {
	lex, _ := ParseLexicon("stroj, elektronka", nil)
	rw := Reward{Lexicon: lex, Lex: 1, Rhyme: 2, Form: 1}
	p := rw.Score("Elektronka v noci\nmá tisíce moci,\nstroj tiše bdí\na o lásce sní.\n")
	if p.Lex != 2 || p.Rhyme != 2.0/3 || p.Form != 1 || p.Total != 2+4.0/3+1 {
		t.Errorf("parts %+v", p)
	}
}

func TestLexiconPrefixAndComments(t *testing.T) {
	lex, err := ParseLexicon("# a comment, with commas\nkyberneti* 2\nstroj", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := lex.Reward("Kybernetika a kybernetik řídí stroj."); got != 2+2+1 {
		t.Errorf("reward %v, want 5", got)
	}
}
