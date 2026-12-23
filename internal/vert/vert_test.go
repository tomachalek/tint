package vert

import (
	"strings"
	"testing"
)

const sample = `<corpus name="test">
<doc id="d1" genre="auto">
<p>
<s>
Nové	nový	AAFS1
auto	auto	NNNS1
<g/>
,	,	Z:
které	který	P4
jsem	být	VB
koupil	koupit	Vp
<g/>
.	.	Z:
</s>
</p>
<p n="2">
<s>
Říká	říkat	VB
„	„	Z:
<g/>
&lt;ahoj&gt;	ahoj	X
<g/>
“	“	Z:
</s>
</p>
</doc>
<doc id="d2" genre="poezie" title="Smutek &amp; žal">
<s>
Smutno	smutno	Db
</s>
</doc>
</corpus>
`

func TestParseTag(t *testing.T) {
	cases := map[string]bool{
		"<doc id=\"1\">": true, "</doc>": true, "<g/>": true, "<s>": true,
		"<": false, "<>": false, "<3": false, "< doc>": false, "<a b>": false,
	}
	for s, want := range cases {
		if _, ok := parseTag(s); ok != want {
			t.Errorf("parseTag(%q) = %v, want %v", s, ok, want)
		}
	}
	ev, _ := parseTag(`<doc id="x y" genre='a'>`)
	if ev.Attrs["id"] != "x y" || ev.Attrs["genre"] != "a" {
		t.Errorf("attrs: %v", ev.Attrs)
	}
}

func TestDocs(t *testing.T) {
	var docs []*Doc
	err := NewReader(strings.NewReader(sample)).Docs(DefaultOptions(), func(d *Doc) error {
		docs = append(docs, d)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 2 {
		t.Fatalf("got %d docs", len(docs))
	}
	want := "Nové auto, které jsem koupil.\nŘíká „<ahoj>“"
	if docs[0].Text != want {
		t.Errorf("text:\n%q\nwant\n%q", docs[0].Text, want)
	}
	if docs[0].Attrs["doc.genre"] != "auto" || docs[0].Attrs["corpus.name"] != "test" {
		t.Errorf("attrs: %v", docs[0].Attrs)
	}
	if docs[0].Tokens != 11 || len(docs[0].Pairs) != 11 || docs[0].Pairs[1] != [2]string{"auto", "auto"} {
		t.Errorf("tokens/pairs: %d %v", docs[0].Tokens, docs[0].Pairs)
	}
	if docs[1].Text != "Smutno" || docs[1].Attrs["doc.title"] != "Smutek & žal" {
		t.Errorf("doc2: %+v", docs[1])
	}
}

func TestSplitLongDocs(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("<doc id=\"big\">\n")
	for i := 0; i < 100; i++ {
		sb.WriteString("<p>\nslovo\tslovo\njiné\tjiný\n</p>\n")
	}
	sb.WriteString("</doc>\n")
	opts := DefaultOptions()
	opts.MaxDocBytes = 100
	n := 0
	err := NewReader(strings.NewReader(sb.String())).Docs(opts, func(d *Doc) error {
		n++
		if d.Attrs["doc.id"] != "big" {
			t.Errorf("chunk lost attrs: %v", d.Attrs)
		}
		return nil
	})
	if err != nil || n < 10 {
		t.Fatalf("n=%d err=%v", n, err)
	}
}

func TestPoetryStanzas(t *testing.T) {
	const poem = `<doc title="Máj">
<lg>
<l>
Byl	být
pozdní	pozdní
večer	večer
</l>
<l>
první	první
máj	máj
</l>
</lg>
<lg>
<l>
večerní	večerní
máj	máj
<g/>
,	,
</l>
</lg>
</doc>
`
	o := DefaultOptions()
	o.ParStruct, o.StanzaStruct = []string{"l"}, []string{"lg"}
	var got string
	err := NewReader(strings.NewReader(poem)).Docs(o, func(d *Doc) error {
		got = d.Text
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	want := "Byl pozdní večer\nprvní máj\n\nvečerní máj,"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// Poetry corpora where verses end with <lb/>, stanzas are <p>; some parts wrap
// every verse in its own <p>, which must not become a one-line stanza.
func TestPoetryLineBreaks(t *testing.T) {
	tok := func(ws ...string) string {
		var sb strings.Builder
		for _, w := range ws {
			if w == "," {
				sb.WriteString("<g/>\n")
			}
			sb.WriteString(w + "\t" + w + "\n")
		}
		return sb.String()
	}
	poem := "<doc id=\"a\">\n<text>\n<p>\n<s>\n<headPoem>\n" + tok("JARO") + "</headPoem>\n</s>\n</p>\n" +
		"<p>\n<s>\n" + tok("Tvá", "loď", "jde", ",") + "<lb/>\n" + tok("v", "modré", "vlny") + "<lb/>\n</s>\n</p>\n" +
		"<p>\n" + tok("druhá", "sloka") + "<lb/>\n" + tok("konec") + "</p>\n</text>\n</doc>\n" +
		"<doc id=\"b\">\n<text>\n" +
		"<p>\n<line>\n<s>\n" + tok("první", "verš") + "</s>\n</line>\n<lb/>\n</p>\n" +
		"<p>\n<line>\n<s>\n" + tok("druhý", "verš") + "</s>\n</line>\n<lb/>\n</p>\n" +
		"<p>\n<line>\n<s>\n" + tok("třetí") + "</s>\n</line>\n<lb/>\n</p>\n</text>\n</doc>\n"
	o := DefaultOptions()
	o.ParStruct, o.StanzaStruct, o.StanzaMinLines = []string{"lb", "line"}, []string{"p"}, 2
	var got []string
	err := NewReader(strings.NewReader(poem)).Docs(o, func(d *Doc) error {
		got = append(got, d.Text)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"JARO\nTvá loď jde,\nv modré vlny\n\ndruhá sloka\nkonec", "první verš\ndruhý verš\ntřetí"}
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("got %q\nwant %q", got, want)
	}
}
