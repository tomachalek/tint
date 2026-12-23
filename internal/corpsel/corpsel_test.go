package corpsel

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"tint/internal/vert"
)

// tokens writes a vertical sentence: words separated by spaces, "~" before
// a word means glue; columns are word, lemma (lowercased word), tag.
func tokens(s string) string {
	var sb strings.Builder
	for _, w := range strings.Fields(s) {
		if strings.HasPrefix(w, "~") {
			sb.WriteString("<g/>\n")
			w = w[1:]
		}
		tag := "NN"
		switch w {
		case "a", "ale":
			tag = "J^"
		case "v", "na":
			tag = "RR"
		}
		sb.WriteString(w + "\t" + strings.ToLower(w) + "\t" + tag + "\n")
	}
	return sb.String()
}

const (
	techP  = "Počítač spustil program ~, robot zpracoval data ~."
	plainP = "Pes běžel po louce a kočka spala na slunci ~."
)

func corpus() string {
	return `<doc id="d1" genre="tech">` + "\n" +
		"<p>\n" + tokens(plainP) + "</p>\n" +
		"<p>\n" + tokens(techP) + "</p>\n" +
		"<p>\n" + tokens(techP) + "</p>\n" +
		"<p>\n" + tokens(plainP) + "</p>\n" +
		"<p>\n" + tokens(techP) + "</p>\n" +
		"</doc>\n" +
		`<doc id="d2">` + "\n<p>\n" + tokens(plainP) + "</p>\n</doc>\n"
}

func writeTemp(t *testing.T, s string) string {
	p := filepath.Join(t.TempDir(), "c.vert")
	if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func docs(t *testing.T, s string, vo vert.Options) []*vert.Doc {
	var out []*vert.Doc
	if err := vert.NewReader(strings.NewReader(s)).Docs(vo, func(d *vert.Doc) error {
		out = append(out, d)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestLexicon(t *testing.T) {
	l, err := ParseLexicon("# comment\npočítač, kyberneti* 2\nrobot 1.5")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		k  string
		w  float32
		ok bool
	}{{"Počítač", 1, true}, {"kybernetika", 2, true}, {"robot", 1.5, true}, {"robota", 0, false}, {"comment", 0, false}} {
		if _, w, ok := l.Match(c.k); ok != c.ok || w != c.w {
			t.Errorf("Match(%q) = %v %v, want %v %v", c.k, w, ok, c.w, c.ok)
		}
	}
}

func TestSelectParagraphs(t *testing.T) {
	in := writeTemp(t, corpus())
	lex, _ := ParseLexicon("počítač, program, robot, data")
	o := Options{LemmaCol: 1, TagCol: 2, Unit: "p", MinDistinct: 2, MinDensity: 100}
	res, err := Score([]string{in}, lex, o)
	if err != nil {
		t.Fatal(err)
	}
	if res.Units != 6 || res.Positions != 3*10+3*8 {
		t.Fatalf("units %d positions %d", res.Units, res.Positions)
	}
	res.Choose(o)
	if res.Selected != 3 {
		t.Fatalf("selected %d units, want 3", res.Selected)
	}
	var sb strings.Builder
	if err := Write([]string{in}, res, o, &sb); err != nil {
		t.Fatal(err)
	}
	// paragraphs 2+3 are adjacent and stay in one document, 5 starts another
	ds := docs(t, sb.String(), vert.DefaultOptions())
	if len(ds) != 2 {
		t.Fatalf("got %d documents:\n%s", len(ds), sb.String())
	}
	want := "Počítač spustil program, robot zpracoval data."
	if ds[0].Text != want+"\n"+want || ds[1].Text != want || ds[0].Attrs["doc.genre"] != "tech" {
		t.Errorf("documents %q %q %v", ds[0].Text, ds[1].Text, ds[0].Attrs)
	}

	// a budget keeps only what fits
	o.Budget = 15
	res.Choose(o)
	if res.Selected != 1 || res.SelectedPositions != 8 {
		t.Errorf("budget: selected %d units / %d positions", res.Selected, res.SelectedPositions)
	}
}

func TestSelectWholeDocuments(t *testing.T) {
	in := writeTemp(t, corpus())
	lex, _ := ParseLexicon("robot")
	o := Options{LemmaCol: 1, MinDensity: 1}
	res, err := Score([]string{in}, lex, o)
	if err != nil {
		t.Fatal(err)
	}
	res.Choose(o)
	var sb strings.Builder
	if err := Write([]string{in}, res, o, &sb); err != nil {
		t.Fatal(err)
	}
	if strings.Count(sb.String(), "<doc") != 1 || !strings.HasPrefix(sb.String(), `<doc id="d1"`) ||
		!strings.HasSuffix(sb.String(), "</doc>\n") || strings.Contains(sb.String(), "d2") {
		t.Errorf("output:\n%s", sb.String())
	}
}

func TestVersify(t *testing.T) {
	long := "Stroj myslí v noci ~, když spí lidé a města ~, elektrony běží po drátech tiše a rychle ~. " +
		"Paměť svítí ~. Program běží dál bez konce a bez únavy v temném sále plném drátů ~."
	in := writeTemp(t, "<doc id=\"x\">\n<p>\n"+tokens(long)+"</p>\n<p>\n"+tokens(techP)+"</p>\n</doc>\n")
	lex, _ := ParseLexicon("stroj, program")
	o := Options{LemmaCol: 1, TagCol: 2, MinDensity: 1, Versify: &VerseOptions{}}
	res, err := Score([]string{in}, lex, o)
	if err != nil {
		t.Fatal(err)
	}
	res.Choose(o)
	var sb strings.Builder
	if err := Write([]string{in}, res, o, &sb); err != nil {
		t.Fatal(err)
	}
	vo := vert.DefaultOptions()
	vo.ParStruct, vo.StanzaStruct = []string{"l"}, []string{"lg"}
	ds := docs(t, sb.String(), vo)
	if len(ds) != 1 {
		t.Fatalf("got %d documents:\n%s", len(ds), sb.String())
	}
	want := `Stroj myslí v noci,
když spí lidé a města,
elektrony běží po drátech tiše a rychle.
Paměť svítí.

Program běží dál bez konce a bez únavy
v temném sále plném drátů.

Počítač spustil program,
robot zpracoval data.`
	if ds[0].Text != want {
		t.Errorf("versified:\n%s\n\nwant:\n%s", ds[0].Text, want)
	}
}
