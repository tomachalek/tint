package main

import (
	"bufio"
	"fmt"
	"math/rand/v2"
	"os"
	"strings"
)

// A tiny template grammar producing Czech sentences in three "genres". It
// exists so the whole pipeline (prep, train, GUI, steering) can be tried
// without a real corpus. Each phrase is "word/lemma word/lemma ...";
// a missing lemma means lemma = lowercased word.

var demoSubjects = []string{
	"Řidič/řidič", "Mechanik/mechanik", "Soused/soused", "Můj/můj bratr/bratr", "Starý/starý pán/pán",
	"Malý/malý chlapec/chlapec", "Děda/děda", "Učitel/učitel", "Pan/pan Novák/Novák",
}

var demoGenres = map[string]struct {
	verbs, objects, places, extra []string
}{
	"auto": {
		verbs:   []string{"opravil/opravit", "umyl/umýt", "koupil/koupit", "prodal/prodat", "zaparkoval/zaparkovat", "nastartoval/nastartovat", "řídil/řídit", "natankoval/natankovat"},
		objects: []string{"staré/starý auto/auto", "nový/nový motor/motor", "červený/červený vůz/vůz", "sportovní/sportovní auto/auto", "rodinné/rodinný auto/auto", "velkou/velký dodávku/dodávka", "rychlý/rychlý kabriolet/kabriolet"},
		places:  []string{"v/v garáži/garáž", "na/na parkovišti/parkoviště", "u/u benzínky/benzínka", "před/před domem/dům", "na/na dálnici/dálnice", "v/v servisu/servis"},
		extra: []string{"Motor/motor tiše/tiše vrněl/vrnět", "Na/na dálnici/dálnice bylo/být plno/plno aut/auto",
			"Pneumatiky/pneumatika zaskřípaly/zaskřípat v/v zatáčce/zatáčka", "Benzín/benzín zase/zase zdražil/zdražit",
			"Auto/auto mělo/mít nový/nový výfuk/výfuk"},
	},
	"smutek": {
		verbs:   []string{"tiše/tiše plakal/plakat", "smutně/smutně vzpomínal/vzpomínat", "zůstal/zůstat úplně/úplně sám/sám", "ztratil/ztratit naději/naděje", "dlouho/dlouho mlčel/mlčet", "hleděl/hledět do/do deště/déšť"},
		objects: []string{""},
		places:  []string{"celou/celý noc/noc", "v/v prázdném/prázdný pokoji/pokoj", "po/po pohřbu/pohřeb", "za/za studeného/studený rána/ráno", "u/u okna/okno", "na/na opuštěném/opuštěný nádraží/nádraží"},
		extra: []string{"Bylo/být mu/on smutno/smutno", "Slzy/slza mu/on tekly/téct po/po tváři/tvář",
			"Nikdo/nikdo nepřišel/přijít", "Všechno/všechen bylo/být šedé/šedý a/a prázdné/prázdný",
			"Srdce/srdce ho/on bolelo/bolet"},
	},
	"priroda": {
		verbs:   []string{"zasadil/zasadit", "viděl/vidět", "pozoroval/pozorovat", "fotografoval/fotografovat", "našel/najít", "zaléval/zalévat"},
		objects: []string{"mladý/mladý strom/strom", "srnku/srnka", "ptáky/pták", "rozkvetlou/rozkvetlý louku/louka", "starý/starý dub/dub", "malou/malý veverku/veverka", "lesní/lesní jahody/jahoda"},
		places:  []string{"v/v lese/les", "na/na kopci/kopec", "u/u řeky/řeka", "za/za vesnicí/vesnice", "na/na zahradě/zahrada", "v/v horách/hora"},
		extra: []string{"Slunce/slunce svítilo/svítit nad/nad lesem/les", "Ptáci/pták zpívali/zpívat",
			"Řeka/řeka klidně/klidně tekla/téct", "Na/na louce/louka kvetly/kvést květiny/květina"},
	},
}

type wl struct{ word, lemma string }

func parsePhrase(s string) []wl {
	var out []wl
	for _, part := range strings.Fields(s) {
		w, l, ok := strings.Cut(part, "/")
		if !ok {
			l = strings.ToLower(w)
		}
		out = append(out, wl{w, l})
	}
	return out
}

func writeDemoCorpus(path string, docs int, seed uint64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	r := rand.New(rand.NewPCG(seed, 1))
	pick := func(xs []string) []wl { return parsePhrase(xs[r.IntN(len(xs))]) }
	genres := []string{"auto", "smutek", "priroda"}
	fmt.Fprintln(w, `<corpus name="demo">`)
	for d := 0; d < docs; d++ {
		g := genres[d%len(genres)]
		gd := demoGenres[g]
		fmt.Fprintf(w, "<doc id=\"d%d\" genre=\"%s\">\n", d, g)
		for p := 0; p < 2+r.IntN(4); p++ {
			fmt.Fprintln(w, "<p>")
			for s := 0; s < 2+r.IntN(4); s++ {
				var sent []wl
				if r.IntN(4) == 0 {
					sent = pick(gd.extra)
				} else {
					sent = append(sent, pick(demoSubjects)...)
					sent = append(sent, pick(gd.verbs)...)
					sent = append(sent, pick(gd.objects)...)
					sent = append(sent, pick(gd.places)...)
				}
				fmt.Fprintln(w, "<s>")
				for _, t := range sent {
					fmt.Fprintf(w, "%s\t%s\n", t.word, t.lemma)
				}
				fmt.Fprintln(w, "<g/>")
				fmt.Fprintln(w, ".\t.")
				fmt.Fprintln(w, "</s>")
			}
			fmt.Fprintln(w, "</p>")
		}
		fmt.Fprintln(w, "</doc>")
	}
	fmt.Fprintln(w, "</corpus>")
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
