package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"

	"tint/internal/modelpkg"
)

// multiFlag collects a repeatable string flag.
type multiFlag []string

func (m *multiFlag) String() string     { return strings.Join(*m, ", ") }
func (m *multiFlag) Set(v string) error { *m = append(*m, v); return nil }

func cmdPack(args []string) error {
	fs := flag.NewFlagSet("pack", flag.ExitOnError)
	src := fs.String("m", "", "source: a checkpoint (+ its data directory) or a package to derive from")
	dataDir := fs.String("data", "", "data directory with the tokenizer and forms (default: the one stored in the checkpoint)")
	out := fs.String("o", "", "output package (.tint)")
	name := fs.String("name", "", "model name")
	desc := fs.String("desc", "", "one-line description")
	readme := fs.String("readme", "", "file with a longer description (packed as README.md)")
	var prompts, steers, drops multiFlag
	fs.Var(&prompts, "prompt", "example prompt (repeatable; replaces the source package's prompts; \\n = new line)")
	fs.Var(&steers, "steer", "add a steering vector: NAME=FILE[:ALPHA[:DESCRIPTION]] (repeatable)")
	fs.Var(&drops, "drop-steer", "leave out a steering vector of the source package (repeatable)")
	noForms := fs.Bool("no-forms", false, "leave out the word forms index (only used by RL dictionaries)")
	temp := fs.Float64("t", 0, "recommended temperature")
	topk := fs.Int("k", 0, "recommended top-k")
	rep := fs.Float64("rep", 0, "recommended repetition penalty")
	noRep := fs.Int("no-repeat", 0, "recommended no-repeat n-gram size (0 = off)")
	clear := fs.Bool("clear-defaults", false, "drop the source package's recommended settings")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: tint pack -m model.ckpt|model.tint -o out.tint [flags]

Packs everything needed to run a model into one file: weights (without the
optimizer state), tokenizer, word forms, steering vectors, recommended
generation settings and example prompts. A package given as -m is copied,
with the changes given by the flags (packages themselves are never modified).

example:
  tint pack -m model-rl.ckpt -o bard.tint -name "Electronic Bard" -no-repeat 4 \
      -steer cyber=steer-cyber.json:0.5:"more technical" -prompt 'Ó kybernetiko,\n'`)
		fs.PrintDefaults()
	}
	fs.Parse(args)
	if *src == "" || *out == "" || fs.NArg() > 0 {
		fs.Usage()
		os.Exit(2)
	}
	if !strings.HasSuffix(*out, modelpkg.Ext) {
		return fmt.Errorf("the output should end in %s", modelpkg.Ext)
	}
	l, err := modelpkg.Load(*src, *dataDir)
	if err != nil {
		return err
	}
	c, err := l.Contents()
	if errors.Is(err, modelpkg.ErrNoCorpus) {
		return fmt.Errorf("the checkpoint records no data directory: give -data DIR (for the tokenizer)")
	}
	if err != nil {
		return err
	}
	man := &c.Manifest
	man.Source = *src
	if man.Name == "" {
		man.Name = strings.TrimSuffix(strings.TrimSuffix(baseName(*src), ".ckpt"), modelpkg.Ext)
	}
	given := flagsGiven(fs)
	if given("name") {
		man.Name = *name
	}
	if given("desc") {
		man.Description = *desc
	}
	if *readme != "" {
		if c.Readme, err = os.ReadFile(*readme); err != nil {
			return err
		}
	}
	if len(prompts) > 0 {
		man.Prompts = nil
		for _, p := range prompts {
			man.Prompts = append(man.Prompts, strings.ReplaceAll(p, `\n`, "\n"))
		}
	}
	if *noForms {
		c.Forms = nil
	}
	if *clear {
		man.Defaults = modelpkg.Defaults{}
	}
	d := &man.Defaults
	if given("t") {
		v := float32(*temp)
		d.Temperature = &v
	}
	if given("k") {
		d.TopK = topk
	}
	if given("rep") {
		v := float32(*rep)
		d.RepeatPenalty = &v
	}
	if given("no-repeat") {
		d.NoRepeat = noRep
	}
	for _, n := range drops {
		if _, ok := c.Steer[n]; !ok {
			return fmt.Errorf("-drop-steer: the source has no steering vector %q", n)
		}
		delete(c.Steer, n)
	}
	for _, s := range steers {
		n, rest, ok := strings.Cut(s, "=")
		if !ok || n == "" || strings.ContainsAny(n, "/\\") {
			return fmt.Errorf("-steer: want NAME=FILE[:ALPHA[:DESCRIPTION]], got %q", s)
		}
		parts := strings.SplitN(rest, ":", 3)
		b, err := os.ReadFile(parts[0])
		if err != nil {
			return err
		}
		c.Steer[n] = b
		info := modelpkg.SteerInfo{Name: n}
		if len(parts) > 1 && parts[1] != "" {
			a, err := strconv.ParseFloat(parts[1], 32)
			if err != nil {
				return fmt.Errorf("-steer %s: bad alpha %q", n, parts[1])
			}
			info.Alpha = float32(a)
		}
		if len(parts) > 2 {
			info.Description = parts[2]
		}
		// replace the old entry (Write keeps alpha/description from the manifest)
		kept := man.Steer[:0]
		for _, e := range man.Steer {
			if e.Name != n {
				kept = append(kept, e)
			}
		}
		man.Steer = append(kept, info)
	}
	if err := modelpkg.Write(*out, c); err != nil {
		return err
	}
	pkg, err := modelpkg.Open(*out)
	if err != nil {
		return err
	}
	st, _ := os.Stat(*out)
	fmt.Printf("wrote %s (%.1f MB)\n", *out, float64(st.Size())/1e6)
	printManifest(pkg)
	return nil
}

func baseName(p string) string {
	if i := strings.LastIndexAny(p, `/\`); i >= 0 {
		return p[i+1:]
	}
	return p
}

// printManifest shows a package's metadata.
func printManifest(p *modelpkg.Package) {
	m := p.Manifest
	fmt.Printf("  name:        %s\n", m.Name)
	if m.Description != "" {
		fmt.Printf("  description: %s\n", m.Description)
	}
	fmt.Printf("  model:       %.2fM params, vocab %d, dim %d, %d layers × %d heads, ctx %d (step %d)\n",
		float64(m.Params)/1e6, m.Config.Vocab, m.Config.Dim, m.Config.Layers, m.Config.Heads, m.Config.Ctx, m.Step)
	fmt.Printf("  created:     %s from %s (format %d)\n", m.Created, m.Source, m.Format)
	var ds []string
	d := m.Defaults
	if d.Temperature != nil {
		ds = append(ds, fmt.Sprintf("temperature %g", *d.Temperature))
	}
	if d.TopK != nil {
		ds = append(ds, fmt.Sprintf("top-k %d", *d.TopK))
	}
	if d.RepeatPenalty != nil {
		ds = append(ds, fmt.Sprintf("repetition penalty %g", *d.RepeatPenalty))
	}
	if d.NoRepeat != nil {
		ds = append(ds, fmt.Sprintf("no-repeat %d", *d.NoRepeat))
	}
	if len(ds) > 0 {
		fmt.Printf("  defaults:    %s\n", strings.Join(ds, ", "))
	}
	for _, pr := range m.Prompts {
		fmt.Printf("  prompt:      %q\n", pr)
	}
	for _, s := range m.Steer {
		fmt.Printf("  steering:    %s (layer %d", s.Name, s.Layer)
		if s.Alpha != 0 {
			fmt.Printf(", alpha %g", s.Alpha)
		}
		fmt.Print(")")
		if s.Description != "" {
			fmt.Printf(" %s", s.Description)
		}
		fmt.Println()
	}
	fmt.Printf("  files:      ")
	for _, n := range sortedKeys(m.Files) {
		fmt.Printf(" %s (%.1f MB)", n, float64(m.Files[n].Size)/1e6)
	}
	fmt.Println()
}

func sortedKeys(m map[string]modelpkg.FileInfo) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
