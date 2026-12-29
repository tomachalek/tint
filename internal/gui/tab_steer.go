package gui

import (
	"context"
	"errors"
	"fmt"
	"image/color"
	"path/filepath"
	"sort"
	"strings"

	"gioui.org/layout"
	"gioui.org/unit"
	"gioui.org/widget"
	"gioui.org/widget/material"

	"tint/internal/data"
	"tint/internal/model"
	"tint/internal/modelpkg"
	"tint/internal/steer"
)

type steerItem struct {
	v         *steer.Vector
	label     string // display name (default: the set specs)
	alpha     *sliderRow
	on        widget.Bool
	del       widget.Clickable
	lastAlpha float32
	lastOn    bool
}

type rlMsg struct {
	stats *steer.RLStats
	snap  *model.Model
	rolls []*steer.Rollout
	err   error
	done  bool
}

type steerTab struct {
	a     *App
	items []*steerItem

	setA, setB  widget.Editor
	layer       *sliderRow
	btnCompute  widget.Clickable
	computing   bool
	vecCh       chan any
	corpus      *steer.Corpus
	corpusCh    chan any
	loading     bool
	attrSummary string
	msg         string

	// RL
	human      bool
	btnLex     widget.Clickable
	btnHuman   widget.Clickable
	lex        widget.Editor
	beta       *sliderRow
	rlLR       *sliderRow
	btnRLStart widget.Clickable
	btnRLStop  widget.Clickable
	btnSample  widget.Clickable
	btnUpdate  widget.Clickable
	btnSave    widget.Clickable
	btnRevert  widget.Clickable
	savePath   widget.Editor
	rl         *steer.RL
	origin     *model.Model
	rlCancel   context.CancelFunc
	rlCh       chan rlMsg
	rlBusy     bool
	rlLoop     bool
	pending    func() // action waiting for the corpus to load
	lexicon    steer.Lexicon
	statX      []float32
	reward, kl []float32
	lastStats  steer.RLStats
	rolls      []*steer.Rollout
	votes      []float32
	good, bad  []widget.Clickable
	rlMsgText  string
	unsaved    bool // RL changed the weights since the last save
}

func (s *steerTab) init(a *App) {
	s.a = a
	s.setA.SingleLine = true
	s.setB.SingleLine = true
	s.setA.SetText("filter:genre=auto")
	s.setB.SetText("random")
	s.layer = newSlider(1, float32(a.cfg.Layers), float32(a.cfg.Layers/2+1))
	s.lex.SetText("auto 1, motor 1, řidič 1, silnice 1, benzín 1")
	s.beta = newSlider(0, 0.5, 0.05)
	s.rlLR = newSlider(1e-5, 3e-4, 5e-5)
	s.rlLR.fmtFn = func(v float32) string { return fmt.Sprintf("%.1e", v) }
	s.savePath.SingleLine = true
	ext := filepath.Ext(a.opts.Checkpoint) // a package is saved as a derived package
	if ext == "" {
		ext = ".ckpt"
	}
	s.savePath.SetText(strings.TrimSuffix(a.opts.Checkpoint, ext) + "-steered" + ext)
	s.vecCh = make(chan any, 4)
	s.corpusCh = make(chan any, 1)
	s.rlCh = make(chan rlMsg, 256)
	// summarise document attributes for the user
	if docs, err := data.ReadDocs(a.opts.DataDir); err == nil {
		vals := data.AttrValues(docs, 30)
		var keys []string
		for k := range vals {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var parts []string
		for _, k := range keys {
			var vs []string
			for v, n := range vals[k] {
				vs = append(vs, fmt.Sprintf("%s (%d)", v, n))
			}
			sort.Strings(vs)
			if len(vs) > 8 {
				vs = append(vs[:8], "…")
			}
			parts = append(parts, k+": "+strings.Join(vs, ", "))
		}
		s.attrSummary = strings.Join(parts, " · ")
	}
}

func (s *steerTab) addVector(v *steer.Vector) *steerItem {
	it := &steerItem{v: v, alpha: newSlider(-12, 12, 4)}
	it.on.Value = true
	s.items = append(s.items, it)
	return it
}

// active returns the enabled steering vectors.
func (s *steerTab) active() []model.SteerVec {
	var out []model.SteerVec
	for _, it := range s.items {
		if it.on.Value && it.alpha.Value() != 0 {
			out = append(out, model.SteerVec{Layer: it.v.Layer, Vec: it.v.Vec, Alpha: it.alpha.Value()})
		}
	}
	return out
}

func (s *steerTab) rlRunning() bool { return s.rlBusy }

func (s *steerTab) stopRL() {
	if s.rlCancel != nil {
		s.rlCancel()
	}
}

// withCorpus runs f once the corpus is loaded (loading it in the background).
func (s *steerTab) withCorpus(f func()) {
	if s.corpus != nil {
		f()
		return
	}
	s.pending = f
	if s.loading {
		return
	}
	s.loading = true
	s.msg = "loading corpus…"
	a := s.a
	dataDir, pkg, tok := a.opts.DataDir, a.pkg, a.tok // a may get another model meanwhile
	go func() {
		var c *steer.Corpus
		var err error
		if dataDir == "" && pkg != nil {
			// a package without -data: word forms only (RL works with the
			// package's prompts; computing vectors needs the texts)
			c = &steer.Corpus{Tok: tok}
			if c.Forms, err = pkg.Forms(); errors.Is(err, modelpkg.ErrNoMember) {
				err = nil
			}
		} else {
			c, err = steer.LoadCorpus(dataDir, tok)
		}
		if err != nil {
			s.corpusCh <- err
		} else {
			s.corpusCh <- c
		}
		a.wake()
	}()
}

func (s *steerTab) poll() {
	a := s.a
	select {
	case r := <-s.corpusCh:
		s.loading = false
		switch r := r.(type) {
		case error:
			s.msg = "corpus: " + r.Error()
			s.pending = nil
		case *steer.Corpus:
			s.corpus = r
			s.msg = ""
			if f := s.pending; f != nil {
				s.pending = nil
				f()
			}
		}
	default:
	}
	select {
	case r := <-s.vecCh:
		s.computing = false
		switch r := r.(type) {
		case error:
			s.msg = r.Error()
		case *steer.Vector:
			s.addVector(r)
			s.msg = fmt.Sprintf("computed %q at layer %d (|v| = %.2f, typical residual norm %.2f)", r.Name, r.Layer+1, r.Norm(), r.ResidNorm)
			a.pushSteer()
			a.requestAnalysis()
		}
	default:
	}
	for {
		var m rlMsg
		select {
		case m = <-s.rlCh:
		default:
			return
		}
		switch {
		case m.err != nil:
			s.rlMsgText = m.err.Error()
			s.rlBusy = false
		case m.stats != nil:
			st := *m.stats
			s.lastStats = st
			s.statX = append(s.statX, float32(st.Step))
			s.reward = append(s.reward, st.MeanReward)
			s.kl = append(s.kl, st.MeanKL)
			s.rlMsgText = fmt.Sprintf("update %d: mean reward %.3f, KL %.3f", st.Step, st.MeanReward, st.MeanKL)
		case m.snap != nil:
			s.unsaved = true
			a.base = m.snap.Clone()
			a.setModel(m.snap)
		case m.rolls != nil:
			s.rolls = m.rolls
			s.votes = make([]float32, len(m.rolls))
			s.good = make([]widget.Clickable, len(m.rolls))
			s.bad = make([]widget.Clickable, len(m.rolls))
			s.rlBusy = false
		case m.done:
			s.rlBusy = false
		}
	}
}

func (s *steerTab) computeVector() {
	a := s.a
	sa, err := steer.ParseSetSpec(strings.TrimSpace(s.setA.Text()))
	if err != nil {
		s.msg = err.Error()
		return
	}
	sb, err := steer.ParseSetSpec(strings.TrimSpace(s.setB.Text()))
	if err != nil {
		s.msg = err.Error()
		return
	}
	layer := int(s.layer.Value()+0.5) - 1
	s.computing = true
	s.msg = "computing steering vector…"
	m := a.base.Clone()
	c := s.corpus
	go func() {
		v, err := steer.Compute(m, c, sa, sb, layer, 48, 1)
		if err != nil {
			s.vecCh <- err
		} else {
			s.vecCh <- v
		}
		a.wake()
	}()
}

func (s *steerTab) ensureRL() error {
	a := s.a
	lex, err := steer.ParseLexicon(s.lex.Text(), s.corpus)
	if err != nil && !s.human {
		return err
	}
	s.lexicon = lex
	if s.rl == nil {
		s.origin = a.base.Clone()
		var ro steer.RLOptions
		if len(s.corpus.Docs) == 0 && a.pkg != nil {
			ro.Prompts = a.pkg.Manifest.Prompts
		}
		rl, err := steer.NewRL(a.base.Clone(), a.tok, s.corpus, ro)
		if err != nil {
			return err
		}
		s.rl = rl
	}
	s.rl.Opts.Beta = s.beta.Value()
	s.rl.Opts.LR = s.rlLR.Value()
	return nil
}

func (s *steerTab) startLexiconRL() {
	if err := s.ensureRL(); err != nil {
		s.rlMsgText = err.Error()
		return
	}
	s.rl.Opts.Batch = 16
	ctx, cancel := context.WithCancel(context.Background())
	s.rlCancel = cancel
	s.rlBusy, s.rlLoop = true, true
	rl, lex, a := s.rl, s.lexicon, s.a
	s.rlMsgText = fmt.Sprintf("RL running; lexicon has %d word forms", len(lex))
	go func() {
		for ctx.Err() == nil {
			rolls, err := rl.Rollouts()
			if err != nil {
				s.rlCh <- rlMsg{err: err}
				break
			}
			rewards := make([]float32, len(rolls))
			for i, r := range rolls {
				rewards[i] = lex.Reward(r.Text)
			}
			st, err := rl.Update(rolls, rewards)
			if err != nil {
				s.rlCh <- rlMsg{err: err}
				break
			}
			s.rlCh <- rlMsg{stats: &st}
			if st.Step%3 == 0 {
				s.rlCh <- rlMsg{snap: rl.Snapshot()}
			}
			a.wake()
		}
		s.rlCh <- rlMsg{snap: rl.Snapshot()}
		s.rlCh <- rlMsg{done: true}
		a.wake()
	}()
}

func (s *steerTab) sampleHuman() {
	if err := s.ensureRL(); err != nil {
		s.rlMsgText = err.Error()
		return
	}
	s.rl.Opts.Batch = 4
	s.rl.Opts.GenLen = 40
	s.rlBusy = true
	rl, a := s.rl, s.a
	go func() {
		rolls, err := rl.Rollouts()
		s.rlCh <- rlMsg{rolls: rolls, err: err}
		a.wake()
	}()
}

func (s *steerTab) updateHuman() {
	if s.rl == nil || len(s.rolls) == 0 {
		return
	}
	s.rl.Opts.Beta = s.beta.Value()
	s.rl.Opts.LR = s.rlLR.Value()
	rolls, votes := s.rolls, append([]float32(nil), s.votes...)
	s.rolls = nil
	s.rlBusy = true
	rl, a := s.rl, s.a
	go func() {
		// a few gradient steps on the same feedback make it noticeable
		var st steer.RLStats
		var err error
		for i := 0; i < 4 && err == nil; i++ {
			st, err = rl.Update(rolls, votes)
		}
		if err != nil {
			s.rlCh <- rlMsg{err: err}
			a.wake()
			return
		}
		s.rlCh <- rlMsg{stats: &st}
		s.rlCh <- rlMsg{snap: rl.Snapshot()}
		next, err := rl.Rollouts()
		s.rlCh <- rlMsg{rolls: next, err: err}
		a.wake()
	}()
}

func (s *steerTab) update(gtx layout.Context) {
	a := s.a
	changed := false
	for i := 0; i < len(s.items); i++ {
		it := s.items[i]
		if it.del.Clicked(gtx) {
			s.items = append(s.items[:i], s.items[i+1:]...)
			i--
			changed = true
			continue
		}
		v := it.alpha.Value()
		if (v != it.lastAlpha && !it.alpha.f.Dragging()) || it.on.Value != it.lastOn {
			it.lastAlpha, it.lastOn = v, it.on.Value
			changed = true
		}
	}
	if changed {
		a.pushSteer()
		a.requestAnalysis()
	}
	if s.btnCompute.Clicked(gtx) && !s.computing {
		s.withCorpus(s.computeVector)
	}
	if s.btnLex.Clicked(gtx) {
		s.human = false
	}
	if s.btnHuman.Clicked(gtx) {
		s.human = true
	}
	if s.btnRLStart.Clicked(gtx) && !s.rlBusy {
		if s.human {
			s.withCorpus(s.sampleHuman)
		} else {
			s.withCorpus(s.startLexiconRL)
		}
	}
	if s.btnRLStop.Clicked(gtx) {
		s.stopRL()
	}
	if s.btnSample.Clicked(gtx) && !s.rlBusy {
		s.withCorpus(s.sampleHuman)
	}
	if s.btnUpdate.Clicked(gtx) && !s.rlBusy {
		s.updateHuman()
	}
	for i := range s.rolls {
		if s.good[i].Clicked(gtx) {
			s.votes[i] = toggle(s.votes[i], 1)
		}
		if s.bad[i].Clicked(gtx) {
			s.votes[i] = toggle(s.votes[i], -1)
		}
	}
	if s.btnSave.Clicked(gtx) {
		path := strings.TrimSpace(s.savePath.Text())
		ck := a.ck
		ck.Config = a.cfg
		ck.TokHash = a.tok.Hash()
		ck.DataDir = a.opts.DataDir
		if s.rl != nil {
			ck.Step += s.rl.Step
		}
		l := &modelpkg.Loaded{Model: a.base, Tok: a.tok, Ckpt: ck, Pkg: a.pkg, DataDir: a.opts.DataDir}
		if err := modelpkg.SaveModel(path, l, ck, a.base.P); err != nil { // .tint = a derived package
			s.rlMsgText = "save failed: " + err.Error()
		} else {
			abs, _ := filepath.Abs(path)
			s.rlMsgText = "saved " + abs
			s.unsaved = false
		}
	}
	if s.btnRevert.Clicked(gtx) && !s.rlBusy && s.origin != nil {
		a.base = s.origin.Clone()
		a.setModel(s.origin.Clone())
		s.rl, s.origin = nil, nil
		s.unsaved = false
		s.rolls = nil
		s.statX, s.reward, s.kl = nil, nil, nil
		s.rlMsgText = "reverted to the weights before RL"
	}
}

func toggle(v, to float32) float32 {
	if v == to {
		return 0
	}
	return to
}

func (s *steerTab) layout(gtx layout.Context) layout.Dimensions {
	s.update(gtx)
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return panel(gtx, s.layoutVectors) }),
		spacer(8),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return panel(gtx, s.layoutRL) }),
	)
}

func editorBox(th *material.Theme, e *widget.Editor, hintTxt string) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		return layout.Inset{Bottom: unit.Dp(4)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
			st := material.Editor(th, e, hintTxt)
			st.TextSize = 14
			d := layout.UniformInset(unit.Dp(4)).Layout(gtx, st.Layout)
			fillRect(gtx, image0(d.Size.X, 1, d.Size.Y-1), colBorder)
			return d
		})
	}
}

func (s *steerTab) layoutVectors(gtx layout.Context) layout.Dimensions {
	th := s.a.th
	ws := []layout.FlexChild{
		layout.Rigid(title(th, "Activation steering")),
		layout.Rigid(hint(th, "A steering vector is the difference between the average residual-stream activation on texts of "+
			"set A and set B at one layer. Adding α·vector while generating pushes the model towards A — no retraining needed. "+
			"Too large α breaks fluency: a nice way to see what the representation encodes.")),
		layout.Rigid(hint(th, "Set syntax: filter:genre=auto (document attributes) · words:auto,motor (texts around these "+
			"lemmas/forms) · file:path.txt (one text per line) · random")),
	}
	if s.attrSummary != "" {
		ws = append(ws, layout.Rigid(hint(th, "Attributes in this corpus: "+s.attrSummary)))
	}
	ws = append(ws,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
				layout.Rigid(label(th, 13, "Set A ", colMuted).Layout),
				layout.Flexed(1, editorBox(th, &s.setA, "filter:genre=…")),
				spacer(12),
				layout.Rigid(label(th, 13, "Set B ", colMuted).Layout),
				layout.Flexed(1, editorBox(th, &s.setB, "random")),
			)
		}),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
				layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
					return s.layer.Layout(gtx, th, "after layer", "%.0f")
				}),
				spacer(12),
				layout.Rigid(btn(th, &s.btnCompute, "Compute vector")),
			)
		}),
	)
	if s.msg != "" {
		ws = append(ws, layout.Rigid(label(th, 13, s.msg, colAccent).Layout))
	}
	for _, it := range s.items {
		it := it
		ws = append(ws, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Inset{Top: unit.Dp(4)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
					layout.Rigid(material.CheckBox(th, &it.on, "").Layout),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						gtx.Constraints.Min.X = gtx.Dp(330)
						gtx.Constraints.Max.X = gtx.Dp(330)
						name := it.label
						if name == "" {
							name = it.v.SetA + " − " + it.v.SetB
						}
						return label(th, 13, fmt.Sprintf("%s (L%d)", name, it.v.Layer+1), color.NRGBA{0x22, 0x22, 0x22, 0xff}).Layout(gtx)
					}),
					layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
						return it.alpha.Layout(gtx, th, "strength α", "%.1f")
					}),
					spacer(8),
					layout.Rigid(btn(th, &it.del, "Remove")),
				)
			})
		}))
	}
	if len(s.items) > 0 {
		ws = append(ws, layout.Rigid(hint(th, "Steering applies to generation and to all visualisations. Try the Predictions "+
			"tab while moving α and watch the next-token distribution shift.")))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
}

func (s *steerTab) layoutRL(gtx layout.Context) layout.Dimensions {
	th := s.a.th
	ws := []layout.FlexChild{
		layout.Rigid(title(th, "Reinforcement learning (REINFORCE with a KL leash)")),
		layout.Rigid(hint(th, "The model writes continuations; each one gets a reward. Continuations better than the batch "+
			"average become more likely, worse ones less likely (policy gradient). A KL penalty (β) against the original model "+
			"keeps the text fluent: watch the trade-off between reward and KL.")),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Flex{}.Layout(gtx,
				layout.Rigid(toggleBtn(th, &s.btnLex, "Lexicon reward", !s.human)),
				layout.Rigid(toggleBtn(th, &s.btnHuman, "Human feedback", s.human)),
			)
		}),
	}
	if !s.human {
		ws = append(ws,
			layout.Rigid(hint(th, "Reward = sum of weights of distinct lexicon words in the continuation. Lemmas are expanded "+
				"to all their word forms using the corpus (forms.tsv). Negative weights punish words, e.g. 'smutný -1'.")),
			layout.Rigid(editorBox(th, &s.lex, "word weight, word weight, …")),
		)
	} else {
		ws = append(ws, layout.Rigid(hint(th, "You are the reward model: mark continuations as good or bad, then press "+
			"'Update model'. Unmarked ones count as neutral (0).")))
	}
	ws = append(ws,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return s.beta.Layout(gtx, th, "KL penalty β", "%.3f") }),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return s.rlLR.Layout(gtx, th, "learning rate", "") }),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			var bs []layout.FlexChild
			if s.human {
				bs = append(bs, layout.Rigid(btn(th, &s.btnSample, "Sample 4 continuations")),
					layout.Rigid(btn(th, &s.btnUpdate, "Update model")))
			} else {
				bs = append(bs, layout.Rigid(btn(th, &s.btnRLStart, "Start")), layout.Rigid(btn(th, &s.btnRLStop, "Stop")))
			}
			bs = append(bs, layout.Rigid(btn(th, &s.btnRevert, "Revert to original weights")))
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx, bs...)
		}),
	)
	if s.rlMsgText != "" || s.rlBusy {
		txt := s.rlMsgText
		if s.rlBusy && s.human {
			txt = "sampling / updating…"
		}
		ws = append(ws, layout.Rigid(label(th, 13, txt, colAccent).Layout))
	}
	if s.human && len(s.rolls) > 0 {
		for i, r := range s.rolls {
			i, r := i, r
			ws = append(ws, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				return layout.Inset{Top: unit.Dp(4)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
					return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
						layout.Rigid(toggleBtn(th, &s.good[i], "Good", s.votes[i] > 0)),
						layout.Rigid(toggleBtn(th, &s.bad[i], "Bad", s.votes[i] < 0)),
						spacer(6),
						layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
							return material.Body2(th, r.Prompt+" ▸ "+strings.ReplaceAll(r.Text, "\n", " ¶ ")).Layout(gtx)
						}),
					)
				})
			}))
		}
	}
	if len(s.statX) > 0 {
		ws = append(ws, spacer(6), layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return lineChart(gtx, th, gtx.Dp(180), []series{
				{Name: "mean reward", X: s.statX, Y: s.reward, Color: colGood, Dots: len(s.statX) < 40},
				{Name: "KL to original", X: s.statX, Y: s.kl, Color: colBad, Dots: len(s.statX) < 40},
			})
		}))
		if !s.human && s.lastStats.Best != "" {
			ws = append(ws,
				layout.Rigid(label(th, 13, "best continuation of the last batch:", colGood).Layout),
				layout.Rigid(material.Body2(th, strings.ReplaceAll(s.lastStats.Best, "\n", " ¶ ")).Layout),
				layout.Rigid(label(th, 13, "worst:", colBad).Layout),
				layout.Rigid(material.Body2(th, strings.ReplaceAll(s.lastStats.Worst, "\n", " ¶ ")).Layout),
			)
		}
	}
	ws = append(ws, spacer(8), layout.Rigid(func(gtx layout.Context) layout.Dimensions {
		return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
			layout.Rigid(label(th, 13, "Save current weights as ", colMuted).Layout),
			layout.Flexed(1, editorBox(th, &s.savePath, "path.ckpt")),
			spacer(8),
			layout.Rigid(btn(th, &s.btnSave, "Save")),
		)
	}))
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
}
