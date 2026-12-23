// Package gui is an interactive explorer for tint models built with Gio:
// it shows token predictions, attention patterns, MLP neurons and the logit
// lens, and lets you train and steer the model while watching it change.
package gui

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"sync/atomic"
	"time"

	"gioui.org/app"
	"gioui.org/font/gofont"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/text"
	"gioui.org/unit"
	"gioui.org/widget"
	"gioui.org/widget/material"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/modelpkg"
	"tint/internal/steer"
)

// Options configures the GUI.
type Options struct {
	Checkpoint string   // model to load (may not exist yet if DataDir is given)
	DataDir    string   // data directory (tokenizer, corpus)
	Preset     string   // model size for a fresh model
	Prompt     string   // initial prompt
	SteerFiles []string // steering vectors to preload
}

const (
	tabPredict = iota
	tabAttention
	tabNeurons
	tabTrain
	tabSteer
	numTabs
)

var tabNames = [numTabs]string{"Predictions", "Attention", "Neurons", "Training", "Steering"}

// App is the GUI state. All fields are owned by the GUI goroutine.
type App struct {
	opts   Options
	win    *app.Window
	th     *material.Theme
	tok    *bpe.Tokenizer
	base   *model.Model // current working weights (never used concurrently)
	cfg    model.Config
	ck     model.Checkpoint
	pkg    *modelpkg.Package // nil unless a package was loaded
	wk     *worker
	an     *Analysis
	status string

	tab     int
	tabBtns [numTabs]widget.Clickable
	page    widget.List

	// text and generation
	editor      widget.Editor
	promptSplit hSplitter // drag bar below the prompt panel; size = editor height
	lastText    string
	tokens      []int32
	generating  bool
	stopGen     atomic.Bool
	btnGen      widget.Clickable
	btnStep     widget.Clickable
	btnStop     widget.Clickable
	btnReset    widget.Clickable
	temp        *sliderRow
	topk        *sliderRow
	noRepeat    *sliderRow
	genLen      *sliderRow
	chips       tokenChips
	selTok      int // selected position in the analysis (-1 = last)

	pred predictTab
	att  attentionTab
	neur neuronTab
	trn  trainTab
	str  steerTab
}

// Run opens the window and blocks until it is closed. It must be called
// from main; it takes over the main goroutine (app.Main).
func Run(o Options) error {
	a := &App{opts: o, selTok: -1}
	if err := a.load(); err != nil {
		return err
	}
	go func() {
		a.win = new(app.Window)
		a.win.Option(app.Title("tint — tiny transformer explorer"), app.Size(unit.Dp(1360), unit.Dp(920)))
		err := a.loop()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}()
	app.Main()
	return nil
}

func (a *App) load() error {
	o := &a.opts
	var m *model.Model
	var tok *bpe.Tokenizer
	if o.Checkpoint != "" {
		if _, err := os.Stat(o.Checkpoint); err == nil {
			l, err := modelpkg.Load(o.Checkpoint, o.DataDir)
			if err != nil {
				return err
			}
			a.ck, m, tok, a.pkg = l.Ckpt, l.Model, l.Tok, l.Pkg
			o.DataDir = l.DataDir // empty for a package without -data
		} else {
			fmt.Fprintf(os.Stderr, "gui: checkpoint %s not found — starting with an UNTRAINED model (use -m to load a trained one)\n", o.Checkpoint)
		}
	}
	if tok == nil {
		if o.DataDir == "" {
			return fmt.Errorf("gui: no data directory (give -data or a checkpoint that records it)")
		}
		var err error
		if tok, err = bpe.Load(filepath.Join(o.DataDir, data.TokenizerFile)); err != nil {
			return err
		}
	}
	a.tok = tok
	if m == nil {
		var err error
		// no checkpoint yet: show a freshly initialised (untrained) model
		cfg, ok := model.Presets[o.Preset]
		if !ok {
			cfg = model.Presets["small"]
		}
		cfg.Vocab = tok.VocabSize()
		m, err = model.New(cfg, 1337)
		if err != nil {
			return err
		}
		a.ck = model.Checkpoint{Config: cfg, TokHash: tok.Hash(), DataDir: o.DataDir}
		a.status = "untrained model — open the Training tab and press Start"
	}
	a.base = m
	a.cfg = m.Cfg
	a.th = material.NewTheme()
	a.th.Shaper = text.NewShaper(text.WithCollection(gofont.Collection()))
	a.th.TextSize = 14
	a.th.Palette.ContrastBg = colAccent
	a.temp = newSlider(0, 2, 0.8)
	a.topk = newSlider(1, 200, 40)
	a.noRepeat = newSlider(0, 8, 0)
	a.noRepeat.fmtFn = func(v float32) string {
		if n := int(math.Round(float64(v))); n > 0 {
			return fmt.Sprint(n)
		}
		return "off"
	}
	a.genLen = newSlider(1, 200, 40)
	a.page.Axis = layout.Vertical
	if a.pkg != nil { // the package's recommended settings and first example prompt
		d := a.pkg.Manifest.Defaults
		if d.Temperature != nil {
			a.temp.Set(*d.Temperature)
		}
		if d.TopK != nil {
			a.topk.Set(float32(*d.TopK))
		}
		if d.NoRepeat != nil {
			a.noRepeat.Set(float32(*d.NoRepeat))
		}
		if o.Prompt == "" && len(a.pkg.Manifest.Prompts) > 0 {
			o.Prompt = a.pkg.Manifest.Prompts[0]
		}
	}
	a.editor.SetText(o.Prompt)
	a.pred.init(a)
	a.att.init(a)
	a.neur.init(a)
	a.trn.init(a)
	a.str.init(a)
	if a.pkg != nil { // packaged steering vectors, switched off, at their recommended strength
		for _, s := range a.pkg.Manifest.Steer {
			v, err := a.pkg.SteerVector(s.Name)
			if err != nil {
				return err
			}
			it := a.str.addVector(v)
			it.label = s.Name // the package's short name instead of the set specs
			if s.Description != "" {
				it.label += ": " + s.Description
			}
			it.on.Value = false
			if s.Alpha != 0 {
				it.alpha.Set(s.Alpha)
			}
		}
	}
	for _, f := range o.SteerFiles {
		var v *steer.Vector
		var err error
		if _, serr := os.Stat(f); serr != nil && a.pkg != nil {
			v, err = a.pkg.SteerVector(f)
		} else {
			v, err = steer.LoadVector(f)
		}
		if err != nil {
			return err
		}
		a.str.addVector(v)
	}
	return nil
}

func (a *App) wake() {
	if a.win != nil {
		a.win.Invalidate()
	}
}

func (a *App) loop() error {
	a.wk = newWorker(a.tok, a.base.Clone(), a.wake)
	a.pushSteer()
	a.retokenize()
	var ops op.Ops
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	go func() {
		for range tick.C {
			if a.trn.running() || a.str.rlRunning() {
				a.wake()
			}
		}
	}()
	for {
		switch e := a.win.Event().(type) {
		case app.DestroyEvent:
			a.trn.stop()
			a.str.stopRL()
			return e.Err
		case app.FrameEvent:
			gtx := app.NewContext(&ops, e)
			a.drain()
			a.trn.poll()
			a.str.poll()
			a.layout(gtx)
			e.Frame(gtx.Ops)
		}
	}
}

// drain consumes worker results.
func (a *App) drain() {
	for {
		select {
		case r := <-a.wk.out:
			a.handle(r)
		default:
			return
		}
	}
}

func (a *App) handle(r workResult) {
	if r.tokens != nil {
		a.tokens = r.tokens
		a.lastText = a.tok.Decode(a.tokens[1:])
		a.editor.SetText(a.lastText)
		if r.genToken {
			a.requestAnalysis()
		}
	}
	if r.analysis != nil {
		a.an = r.analysis
		a.att.invalidate()
		if a.selTok >= len(a.an.Tokens) {
			a.selTok = -1
		}
	}
	if r.genDone {
		a.generating = false
	}
}

// retokenize re-encodes the editor text and asks for a new analysis.
func (a *App) retokenize() {
	txt := a.editor.Text()
	a.lastText = txt
	a.tokens = append([]int32{a.tok.Special(bpe.DocToken)}, a.tok.Encode(txt)...)
	a.selTok = -1
	a.requestAnalysis()
}

func (a *App) requestAnalysis() {
	a.wk.reqs <- workReq{analyze: append([]int32(nil), a.tokens...)}
}

// setModel hands m (which must not be used by the caller afterwards) to
// the analysis worker and refreshes the views.
func (a *App) setModel(m *model.Model) {
	a.wk.reqs <- workReq{setModel: m}
	a.requestAnalysis()
}

// pushSteer sends steering vectors and head ablations to the worker.
func (a *App) pushSteer() {
	a.wk.reqs <- workReq{setSteer: true, steer: a.str.active(), headMask: a.att.maskCopy()}
}

func (a *App) sampleOpts() model.SampleOpts {
	return model.SampleOpts{Temperature: a.temp.Value(), TopK: int(a.topk.Value()), RepeatPenalty: 1.1, RepeatWindow: 32,
		NoRepeatNgram: int(math.Round(float64(a.noRepeat.Value())))}
}

// selected returns the selected analysis position.
func (a *App) selected() int {
	if a.an == nil || len(a.an.Tokens) == 0 {
		return -1
	}
	if a.selTok < 0 || a.selTok >= len(a.an.Tokens) {
		return len(a.an.Tokens) - 1
	}
	return a.selTok
}

func (a *App) update(gtx layout.Context) {
	for i := range a.tabBtns {
		if a.tabBtns[i].Clicked(gtx) {
			a.tab = i
		}
	}
	for {
		ev, ok := a.editor.Update(gtx)
		if !ok {
			break
		}
		if _, ok := ev.(widget.ChangeEvent); ok && !a.generating && a.editor.Text() != a.lastText {
			a.retokenize()
		}
	}
	if a.btnGen.Clicked(gtx) && !a.generating {
		a.startGen(int(a.genLen.Value()))
	}
	if a.btnStep.Clicked(gtx) && !a.generating {
		a.startGen(1)
	}
	if a.btnStop.Clicked(gtx) {
		a.stopGen.Store(true)
	}
	if a.btnReset.Clicked(gtx) && !a.generating {
		a.editor.SetText(a.opts.Prompt)
		a.retokenize()
	}
	if a.an != nil {
		for i := range a.an.Tokens {
			if i < len(a.chips.clicks) && a.chips.clicks[i].Clicked(gtx) {
				if a.selTok == i {
					a.selTok = -1
				} else {
					a.selTok = i
				}
			}
		}
	}
}

func (a *App) startGen(n int) {
	a.generating = true
	a.stopGen.Store(false)
	a.wk.reqs <- workReq{generate: &genReq{prompt: append([]int32(nil), a.tokens...), n: n,
		opts: a.sampleOpts(), seed: uint64(time.Now().UnixNano()), stop: &a.stopGen}}
}

func (a *App) layout(gtx layout.Context) layout.Dimensions {
	a.update(gtx)
	fillRect(gtx, image.Rectangle{Max: gtx.Constraints.Max}, colBg)
	if a.promptSplit.size == 0 {
		a.promptSplit.size = gtx.Dp(90)
	}
	return layout.UniformInset(unit.Dp(10)).Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		winH := gtx.Constraints.Max.Y
		return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
			layout.Rigid(a.layoutHeader),
			spacer(8),
			layout.Rigid(a.layoutPrompt),
			layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				// leave room for the header, buttons and some tab content
				return a.promptSplit.Layout(gtx, gtx.Dp(40), winH-gtx.Dp(260))
			}),
			layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				return material.List(a.th, &a.page).Layout(gtx, 2, func(gtx layout.Context, i int) layout.Dimensions {
					if i == 0 {
						if a.tab == tabTrain || a.tab == tabSteer {
							return layout.Dimensions{}
						}
						return layout.Inset{Bottom: unit.Dp(8)}.Layout(gtx, a.layoutChips)
					}
					switch a.tab {
					case tabPredict:
						return a.pred.layout(gtx)
					case tabAttention:
						return a.att.layout(gtx)
					case tabNeurons:
						return a.neur.layout(gtx)
					case tabTrain:
						return a.trn.layout(gtx)
					case tabSteer:
						return a.str.layout(gtx)
					}
					return layout.Dimensions{}
				})
			}),
			layout.Rigid(a.layoutStatus),
		)
	})
}

func (a *App) layoutHeader(gtx layout.Context) layout.Dimensions {
	var ws []layout.FlexChild
	for i := range a.tabBtns {
		i := i
		ws = append(ws, layout.Rigid(toggleBtn(a.th, &a.tabBtns[i], tabNames[i], a.tab == i)))
	}
	ws = append(ws, layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
		c := a.cfg
		info := fmt.Sprintf("%s params · vocab %d · dim %d · %d layers × %d heads · ctx %d",
			humanInt(c.NumParams()), c.Vocab, c.Dim, c.Layers, c.Heads, c.Ctx)
		l := label(a.th, 12, info, colMuted)
		l.Alignment = text.End
		return layout.Inset{Top: unit.Dp(6)}.Layout(gtx, l.Layout)
	}))
	return layout.Flex{Alignment: layout.Start}.Layout(gtx, ws...)
}

func humanInt(n int) string {
	switch {
	case n >= 1e6:
		return fmt.Sprintf("%.2fM", float64(n)/1e6)
	case n >= 1e3:
		return fmt.Sprintf("%.0fk", float64(n)/1e3)
	}
	return fmt.Sprint(n)
}

func (a *App) layoutPrompt(gtx layout.Context) layout.Dimensions {
	return panel(gtx, func(gtx layout.Context) layout.Dimensions {
		return layout.Flex{}.Layout(gtx,
			layout.Flexed(0.62, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(hint(a.th, "Text (prompt). Edit it freely; generation appends to it.")),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						gtx.Constraints.Min.Y = a.promptSplit.size
						gtx.Constraints.Max.Y = a.promptSplit.size
						e := material.Editor(a.th, &a.editor, "Napište začátek textu…")
						e.TextSize = 15
						return e.Layout(gtx)
					}),
					spacer(6),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return layout.Flex{}.Layout(gtx,
							layout.Rigid(btn(a.th, &a.btnGen, "Generate")),
							layout.Rigid(btn(a.th, &a.btnStep, "+1 token")),
							layout.Rigid(btn(a.th, &a.btnStop, "Stop")),
							layout.Rigid(btn(a.th, &a.btnReset, "Reset")),
						)
					}),
				)
			}),
			spacer(16),
			layout.Flexed(0.38, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return a.temp.Layout(gtx, a.th, "temperature", "%.2f")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return a.topk.Layout(gtx, a.th, "top-k", "%.0f")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return a.noRepeat.Layout(gtx, a.th, "no-repeat n-gram", "%.0f")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return a.genLen.Layout(gtx, a.th, "tokens", "%.0f")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						s := "steering: off"
						if n := len(a.str.active()); n > 0 {
							s = fmt.Sprintf("steering: %d vector(s) active", n)
						}
						if n := a.att.numMasked(); n > 0 {
							s += fmt.Sprintf(" · %d head(s) disabled", n)
						}
						return label(a.th, 12, s, colMuted).Layout(gtx)
					}),
				)
			}),
		)
	})
}

// chipColor colours token chips according to the active tab.
func (a *App) chipColor(i int) color.NRGBA {
	an := a.an
	switch a.tab {
	case tabAttention:
		return a.att.chipColor(i)
	case tabNeurons:
		return a.neur.chipColor(i)
	}
	if i == 0 {
		return color.NRGBA{0xee, 0xee, 0xee, 0xff}
	}
	return surpColor(an.Surprisal[i])
}

func (a *App) layoutChips(gtx layout.Context) layout.Dimensions {
	return panel(gtx, func(gtx layout.Context) layout.Dimensions {
		if a.an == nil || len(a.an.Strs) == 0 {
			return label(a.th, 13, "analysing…", colMuted).Layout(gtx)
		}
		var legend string
		switch a.tab {
		case tabPredict:
			legend = fmt.Sprintf("Tokens coloured by surprise (green = expected, red = surprising). Mean %.2f bits/token. Click a token to inspect it.", a.an.MeanSurprisal)
		case tabAttention:
			legend = a.att.legend()
		case tabNeurons:
			legend = a.neur.legend()
		}
		sel := a.selected()
		return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
			layout.Rigid(hint(a.th, legend)),
			layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				return a.chips.Layout(gtx, a.th, a.an.Strs, a.chipColor, func(i int) bool { return i == sel })
			}),
		)
	})
}

func (a *App) layoutStatus(gtx layout.Context) layout.Dimensions {
	s := a.status
	if a.generating {
		s = "generating…"
	}
	if s == "" {
		return layout.Dimensions{}
	}
	return layout.Inset{Top: unit.Dp(6)}.Layout(gtx, label(a.th, 12, s, colMuted).Layout)
}
