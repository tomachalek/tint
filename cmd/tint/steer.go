package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"tint/internal/modelpkg"
	"tint/internal/steer"
)

func cmdSteer(args []string) error {
	fs := flag.NewFlagSet("steer", flag.ExitOnError)
	ckpt := fs.String("m", "model.ckpt", "checkpoint")
	dataDir := fs.String("data", "", "data directory (default: from checkpoint)")
	a := fs.String("a", "", "set A: filter:genre=auto | words:auto,motor | file:texts.txt")
	b := fs.String("b", "random", "set B (baseline), same syntax as -a")
	layer := fs.Int("layer", -1, "layer (default: middle layer)")
	n := fs.Int("n", 64, "windows per set")
	threadsFlag(fs)
	out := fs.String("o", "steer.json", "output vector file")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: tint steer -a SET [-b SET] [flags]

Computes an activation steering vector mean_residual(A) - mean_residual(B).
Use it with "tint gen -steer steer.json -alpha 4" or load it in the GUI.`)
		fs.PrintDefaults()
	}
	fs.Parse(args)
	if *a == "" {
		fs.Usage()
		os.Exit(2)
	}
	l, err := modelpkg.Load(*ckpt, *dataDir)
	if err != nil {
		return err
	}
	if l.DataDir == "" {
		return fmt.Errorf("computing a steering vector needs texts: %w", modelpkg.ErrNoCorpus)
	}
	m := l.Model
	c, err := l.Corpus()
	if err != nil {
		return err
	}
	sa, err := steer.ParseSetSpec(*a)
	if err != nil {
		return err
	}
	sb, err := steer.ParseSetSpec(*b)
	if err != nil {
		return err
	}
	if *layer < 0 {
		*layer = m.Cfg.Layers / 2
	}
	v, err := steer.Compute(m, c, sa, sb, *layer, *n, 1)
	if err != nil {
		return err
	}
	fmt.Printf("vector %q at layer %d: |v| = %.3f, mean residual norm %.3f\n", v.Name, v.Layer, v.Norm(), v.ResidNorm)
	return v.Save(*out)
}

func cmdRL(args []string) error {
	fs := flag.NewFlagSet("rl", flag.ExitOnError)
	ckpt := fs.String("m", "model.ckpt", "checkpoint or package (.tint) to start from")
	dataDir := fs.String("data", "", "data directory (default: from checkpoint)")
	out := fs.String("o", "model-rl.ckpt", "output: checkpoint, or a package if it ends in .tint (derived from a -m package, or packed with the -data tokenizer)")
	lexS := fs.String("lex", "", `reward lexicon, e.g. "auto 1, motor 1, řidič 1" (lemmas are expanded to forms)`)
	lexF := fs.String("lex-file", "", "reward lexicon file (one 'word weight' per line)")
	lexW := fs.Float64("lex-weight", 1, "weight of the lexicon reward")
	lexCap := fs.Float64("lex-cap", 0, "cap the lexicon reward at this value (0 = no cap); with -rhyme/-form try 3")
	rhymeW := fs.Float64("rhyme", 0, "weight of the end-rhyme reward (0..1 per rollout; try 2)")
	formW := fs.Float64("form", 0, "weight of the verse-form reward (-1..1 per rollout: short lines, no prose; try 1)")
	formWords := fs.String("form-words", "3-9", "words per line that count as verse for -form")
	steps := fs.Int("steps", 200, "RL updates")
	var o steer.RLOptions
	fs.IntVar(&o.Batch, "batch", 16, "rollouts per update")
	fs.IntVar(&o.GenLen, "len", 32, "generated tokens per rollout")
	fs.Var(float32Flag{&o.LR}, "lr", "learning rate (default 5e-5)")
	fs.Var(float32Flag{&o.Beta}, "beta", "KL penalty (default 0.05)")
	threadsFlag(fs)
	prompts := fs.String("prompts", "", "'|' separated prompts (default: starts of corpus documents)")
	useGPU := fs.Bool("gpu", false, "run on the NVIDIA GPU (binary built with \"make cuda\")")
	fp32 := fs.Bool("fp32", false, "GPU: exact float32 math instead of TF32")
	saveEvery := fs.Int("save-every", 0, "also save the policy every N updates as <out>-stepN.ckpt/.tint (pick the best one afterwards)")
	fs.Parse(args)
	l, err := modelpkg.Load(*ckpt, *dataDir)
	if err != nil {
		return err
	}
	m, tok, ck := l.Model, l.Tok, l.Ckpt
	c, err := l.Corpus()
	if err != nil {
		return err
	}
	rw := steer.Reward{Lex: float32(*lexW), Rhyme: float32(*rhymeW), Form: float32(*formW), LexCap: float32(*lexCap)}
	if _, err := fmt.Sscanf(*formWords, "%d-%d", &rw.FormOpts.MinWords, &rw.FormOpts.MaxWords); err != nil {
		return fmt.Errorf("-form-words: want e.g. 3-9")
	}
	switch {
	case *lexF != "":
		rw.Lexicon, err = steer.LoadLexicon(*lexF, c)
	case *lexS != "":
		rw.Lexicon, err = steer.ParseLexicon(*lexS, c)
	case rw.Rhyme == 0 && rw.Form == 0:
		err = fmt.Errorf("give a reward: -lex / -lex-file and/or -rhyme / -form")
	}
	if err != nil {
		return err
	}
	if rw.Lexicon != nil {
		fmt.Printf("lexicon: %d word forms\n", len(rw.Lexicon))
	}
	switch {
	case *prompts != "":
		o.Prompts = strings.Split(*prompts, "|")
	case len(c.Docs) == 0 && l.Pkg != nil && len(l.Pkg.Manifest.Prompts) > 0:
		o.Prompts = l.Pkg.Manifest.Prompts
		fmt.Printf("using the package's %d example prompts\n", len(o.Prompts))
	case len(c.Docs) == 0:
		return fmt.Errorf("give -prompts, or -data for prompts taken from the corpus")
	}
	rl, err := steer.NewRL(m, tok, c, o)
	if err != nil {
		return err
	}
	defer rl.Close()
	if *useGPU {
		if err := rl.UseGPU(!*fp32); err != nil {
			return err
		}
	}
	fmt.Printf("running on %s\n", rl.Device())
	save := func(path string) error {
		if err := rl.Sync(); err != nil {
			return err
		}
		c := ck
		c.Step += rl.Step
		return modelpkg.SaveModel(path, l, c, m.P)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	start := time.Now()
	for i := 0; i < *steps && ctx.Err() == nil; i++ {
		rolls, err := rl.Rollouts()
		if err != nil {
			return err
		}
		rewards := make([]float32, len(rolls))
		var parts steer.RewardParts
		for j, r := range rolls {
			p := rw.Score(r.Text)
			rewards[j] = p.Total
			n := float32(len(rolls))
			parts.Lex += p.Lex / n
			parts.Rhyme += p.Rhyme / n
			parts.Form += p.Form / n
		}
		st, err := rl.Update(rolls, rewards)
		if err != nil {
			return err
		}
		fmt.Printf("rl %4d  reward %.3f  KL %.3f  objective %.3f  |g| %.3f  %s%s\n", st.Step, st.MeanReward, st.MeanKL,
			st.Objective, st.GradNorm, time.Since(start).Truncate(time.Second), partsInfo(rw, parts))
		if st.Step%20 == 0 {
			fmt.Printf("  best:  %s\n  worst: %s\n", oneLine(rolls[0].Prompt+"│"+st.Best), oneLine(rolls[0].Prompt+"│"+st.Worst))
		}
		if *saveEvery > 0 && st.Step%*saveEvery == 0 {
			ext := filepath.Ext(*out)
			p := fmt.Sprintf("%s-step%d%s", strings.TrimSuffix(*out, ext), st.Step, ext)
			if err := save(p); err != nil {
				return err
			}
			fmt.Printf("  saved %s\n", p)
		}
	}
	return save(*out)
}

// partsInfo shows the reward components when more than one is used.
func partsInfo(rw steer.Reward, p steer.RewardParts) string {
	var parts []string
	if rw.Lexicon != nil && rw.Lex != 0 {
		parts = append(parts, fmt.Sprintf("lex %.2f", p.Lex))
	}
	if rw.Rhyme != 0 {
		parts = append(parts, fmt.Sprintf("rhyme %.2f", p.Rhyme))
	}
	if rw.Form != 0 {
		parts = append(parts, fmt.Sprintf("form %.2f", p.Form))
	}
	if len(parts) < 2 {
		return ""
	}
	return "  (" + strings.Join(parts, ", ") + ")"
}

func oneLine(s string) string { return strings.ReplaceAll(s, "\n", " ⏎ ") }
