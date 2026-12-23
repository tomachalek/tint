// Command tint is a tiny transformer playground: prepare a corpus from
// Manatee vertical files, train a small GPT on the CPU, generate text and
// explore the network in a GUI.
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/kern"
	"tint/internal/model"
	"tint/internal/modelpkg"
	"tint/internal/train"
	"tint/internal/vert"
)

const usage = `tint - tiny transformer playground

usage: tint <command> [flags]

commands:
  demo-corpus  write a small synthetic Czech vertical corpus (for trying things out)
  prep         vertical file(s) -> tokenizer + token shards
  train        train (or fine-tune) a model
  gen          generate a continuation of a prompt
  info         show checkpoint / package / data directory information
  pack         pack a model into a single file (.tint) with everything needed to run it
  steer        compute an activation steering vector from two document sets
  rl           steer the model with reinforcement learning (REINFORCE + KL)
  gui          interactive visual explorer
  server       HTTP server streaming generated tokens (SSE) to web pages

run "tint <command> -h" for the command's flags
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	cmd, args := os.Args[1], os.Args[2:]
	// TINT_THREADS limits CPU usage for every command (see also -threads).
	if v := os.Getenv("TINT_THREADS"); v != "" {
		var n int
		fmt.Sscan(v, &n)
		kern.SetThreads(n)
	}
	var err error
	switch cmd {
	case "demo-corpus":
		err = cmdDemo(args)
	case "prep":
		err = cmdPrep(args)
	case "train":
		err = cmdTrain(args)
	case "gen":
		err = cmdGen(args)
	case "info":
		err = cmdInfo(args)
	case "pack":
		err = cmdPack(args)
	case "steer":
		err = cmdSteer(args)
	case "rl":
		err = cmdRL(args)
	case "gui":
		err = cmdGUI(args)
	case "server":
		err = cmdServer(args)
	case "-h", "--help", "help":
		fmt.Print(usage)
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n%s", cmd, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func cmdDemo(args []string) error {
	fs := flag.NewFlagSet("demo-corpus", flag.ExitOnError)
	out := fs.String("o", "demo.vert", "output file")
	docs := fs.Int("docs", 6000, "number of documents")
	fs.Parse(args)
	if err := writeDemoCorpus(*out, *docs, 1); err != nil {
		return err
	}
	fmt.Printf("wrote %s (%d docs; genres auto/smutek/priroda)\n", *out, *docs)
	return nil
}

func cmdPrep(args []string) error {
	fs := flag.NewFlagSet("prep", flag.ExitOnError)
	out := fs.String("o", "data", "output data directory")
	vocab := fs.Int("vocab", 4096, "BPE vocabulary size")
	wordCol := fs.Int("word-col", 0, "column of the word form")
	lemmaCol := fs.Int("lemma-col", 1, "column of the lemma (-1 = none)")
	docStruct := fs.String("doc", "doc", "document structure name")
	par := fs.String("par", "p", "comma separated structures ending with a newline; empty tags count too (poetry: the verse, e.g. l, or lb for <lb/>)")
	stanza := fs.String("stanza", "", "comma separated structures ending with an empty line (poetry: e.g. lg, or p)")
	stanzaMin := fs.Int("stanza-min-lines", 2, "a -stanza structure with fewer lines only ends the line (titles, one <p> per verse)")
	maxPos := fs.Int("max", 0, "use at most this many corpus positions (0 = all)")
	valEvery := fs.Int("val-every", 100, "every n-th document goes to the validation set")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: tint prep [flags] corpus.vert[.gz] ...")
		fs.PrintDefaults()
	}
	fs.Parse(args)
	if fs.NArg() == 0 {
		fs.Usage()
		os.Exit(2)
	}
	vo := vert.DefaultOptions()
	vo.WordCol, vo.LemmaCol, vo.DocStruct = *wordCol, *lemmaCol, *docStruct
	vo.ParStruct = strings.Split(*par, ",")
	if *stanza != "" {
		vo.StanzaStruct = strings.Split(*stanza, ",")
	}
	vo.StanzaMinLines = *stanzaMin
	return data.Prep(data.PrepOptions{Inputs: fs.Args(), OutDir: *out, VocabSize: *vocab, Vert: vo,
		MaxPositions: *maxPos, ValEvery: *valEvery, Log: os.Stdout})
}

// float32Flag adapts a *float32 to flag.Value.
type float32Flag struct{ p *float32 }

func (f float32Flag) String() string {
	if f.p == nil {
		return "0"
	}
	return fmt.Sprint(*f.p)
}
func (f float32Flag) Set(s string) error {
	var v float64
	if _, err := fmt.Sscan(s, &v); err != nil {
		return err
	}
	*f.p = float32(v)
	return nil
}

func trainFlags(fs *flag.FlagSet, o *train.Options) {
	fs.StringVar(&o.DataDir, "data", "data", "data directory (from tint prep)")
	fs.StringVar(&o.Checkpoint, "o", "model.ckpt", "checkpoint path")
	fs.BoolVar(&o.Resume, "resume", true, "resume from the checkpoint if it exists")
	fs.StringVar(&o.InitFrom, "init", "", "initialise from this checkpoint or package (fine-tuning)")
	fs.StringVar(&o.Preset, "preset", "small", "model size: tiny | small | base | medium | large")
	fs.IntVar(&o.Batch, "batch", 16, "batch size (sequences)")
	fs.IntVar(&o.Steps, "steps", 20000, "total optimizer steps")
	o.LR = 1e-3
	fs.Var(float32Flag{&o.LR}, "lr", "peak learning rate")
	fs.IntVar(&o.Warmup, "warmup", 0, "warmup steps (default min(500, steps/10))")
	fs.StringVar(&o.Filter, "filter", "", "train only on documents matching e.g. 'genre=auto' (subcorpus fine-tuning)")
	fs.IntVar(&o.EvalEvery, "eval-every", 250, "validation interval")
	fs.IntVar(&o.SampleEvery, "sample-every", 500, "sample interval")
	fs.IntVar(&o.SaveEvery, "save-every", 1000, "checkpoint interval")
	fs.StringVar(&o.SamplePrompt, "prompt", "", "prompt for periodic samples")
	fs.BoolVar(&o.GPU, "gpu", false, "train on the NVIDIA GPU (binary built with \"make cuda\")")
	fs.BoolVar(&o.FP32, "fp32", false, "GPU: exact float32 math instead of the faster TF32 tensor cores")
	threadsFlag(fs)
}

// threadsFlag adds -threads to a command.
func threadsFlag(fs *flag.FlagSet) {
	fs.Func("threads", "use at most this many CPU threads (default: all; env TINT_THREADS)", func(s string) error {
		var n int
		if _, err := fmt.Sscan(s, &n); err != nil {
			return err
		}
		kern.SetThreads(n)
		return nil
	})
}

func cmdTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	var o train.Options
	trainFlags(fs, &o)
	fs.Parse(args)
	o.LoadInit = modelpkg.LoadParams // -init accepts packages too
	if o.InitFrom != "" && o.Resume {
		if _, err := os.Stat(o.Checkpoint); err == nil {
			fmt.Printf("note: %s exists; resuming it instead of -init (use -resume=false to restart)\n", o.Checkpoint)
		}
	}
	t, err := train.New(o)
	if err != nil {
		return err
	}
	defer t.Close()
	cfg := t.Model.Cfg
	fmt.Printf("training on %s\n", t.Device())
	fmt.Printf("model: %d params (vocab %d, dim %d, layers %d, heads %d, ctx %d), starting at step %d/%d\n",
		len(t.Model.P.All), cfg.Vocab, cfg.Dim, cfg.Layers, cfg.Heads, cfg.Ctx, t.Step, t.Opts.Steps)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	var lastPrint time.Time
	err = t.Run(ctx, func(m train.Metrics) {
		if !math.IsNaN(float64(m.ValLoss)) || time.Since(lastPrint) > 5*time.Second || m.Step == m.Steps {
			lastPrint = time.Now()
			v := ""
			if !math.IsNaN(float64(m.ValLoss)) {
				v = fmt.Sprintf(" val %.3f", m.ValLoss)
			}
			fmt.Printf("step %6d/%d  loss %.3f%s  lr %.2e  |g| %.2f  %.0f tok/s  %s\n",
				m.Step, m.Steps, m.Loss, v, m.LR, m.GradNorm, m.TokPerSec, m.Elapsed.Truncate(time.Second))
		}
		if m.Sample != "" {
			fmt.Printf("--- sample ---\n%s\n--------------\n", m.Sample)
		}
	})
	if ctx.Err() != nil {
		fmt.Println("interrupted; checkpoint saved")
	}
	return err
}

// flagsGiven returns a function reporting whether a flag was set on the
// command line (packaged defaults apply only to flags that were not).
func flagsGiven(fs *flag.FlagSet) func(string) bool {
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	return func(name string) bool { return set[name] }
}

func cmdGen(args []string) error {
	fs := flag.NewFlagSet("gen", flag.ExitOnError)
	ckpt := fs.String("m", "model.ckpt", "model: checkpoint or package (.tint)")
	dataDir := fs.String("data", "", "data directory (default: the one stored in the checkpoint; not needed for a package)")
	n := fs.Int("n", 100, "tokens to generate")
	temp := fs.Float64("t", 0.8, "temperature")
	topk := fs.Int("k", 40, "top-k")
	rep := fs.Float64("rep", 1.1, "repetition penalty")
	noRep := fs.Int("no-repeat", 0, "never repeat a sequence of this many tokens (0 = off; 3-4 break loops, but also refrains)")
	num := fs.Int("num", 1, "number of samples")
	seed := fs.Uint64("seed", 0, "random seed (0 = time)")
	steer := fs.String("steer", "", "steering vector: a file (from tint steer) or the name of one in the package")
	alpha := fs.Float64("alpha", 4, "steering strength")
	threadsFlag(fs)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: tint gen [flags] [prompt]")
		fs.PrintDefaults()
	}
	fs.Parse(args)
	l, err := modelpkg.Load(*ckpt, *dataDir)
	if err != nil {
		return err
	}
	m, tok := l.Model, l.Tok
	given := flagsGiven(fs)
	if *steer != "" {
		sv, a, err := l.Steer(*steer)
		if err != nil {
			return err
		}
		if a != 0 && !given("alpha") {
			*alpha = float64(a)
		}
		m.Steer = []model.SteerVec{{Layer: sv.Layer, Vec: sv.Vec, Alpha: float32(*alpha)}}
	}
	if *seed == 0 {
		*seed = uint64(time.Now().UnixNano())
	}
	rng := rand.New(rand.NewPCG(*seed, 7))
	prompts := []string{strings.Join(fs.Args(), " ")}
	if fs.NArg() == 0 && l.Pkg != nil && len(l.Pkg.Manifest.Prompts) > 0 {
		prompts = l.Pkg.Manifest.Prompts // the package's example prompts, in turn
	}
	opts := model.SampleOpts{Temperature: float32(*temp), TopK: *topk, RepeatPenalty: float32(*rep), RepeatWindow: 32,
		NoRepeatNgram: *noRep}
	l.SampleDefaults(&opts, given)
	doc := tok.Special(bpe.DocToken)
	for i := 0; i < *num; i++ {
		prompt := prompts[i%len(prompts)]
		ids := append([]int32{doc}, tok.Encode(prompt)...)
		fmt.Print(prompt)
		prev := len(tok.Decode(ids[1:]))
		out := m.Generate(ids, *n, opts, rng, doc, nil)
		text := tok.Decode(out[1:])
		text = strings.TrimSuffix(text, bpe.DocToken)
		fmt.Println(text[min(prev, len(text)):])
		if *num > 1 {
			fmt.Println("---")
		}
	}
	return nil
}

func cmdInfo(args []string) error {
	fs := flag.NewFlagSet("info", flag.ExitOnError)
	fs.Parse(args)
	for _, a := range fs.Args() {
		if st, err := os.Stat(a); err == nil && st.IsDir() {
			meta, err := data.ReadMeta(a)
			if err != nil {
				return err
			}
			fmt.Printf("%s: %+v\n", a, meta)
			docs, err := data.ReadDocs(a)
			if err == nil {
				for k, vals := range data.AttrValues(docs, 50) {
					fmt.Printf("  %s: %v\n", k, vals)
				}
			}
			continue
		}
		if modelpkg.IsPackage(a) {
			pkg, err := modelpkg.Open(a)
			if err != nil {
				return err
			}
			fmt.Printf("%s: model package\n", a)
			printManifest(pkg)
			if err := pkg.Verify(); err != nil {
				return err
			}
			fmt.Println("  checksums:   OK")
			continue
		}
		ck, p, opt, err := model.Load(a)
		if err != nil {
			return err
		}
		fmt.Printf("%s: step %d, %d params, config %+v, optimizer state: %v, data: %s\n",
			a, ck.Step, len(p.All), ck.Config, opt != nil, ck.DataDir)
	}
	return nil
}
