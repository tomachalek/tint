package gui

import (
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"time"

	"gioui.org/gpu/headless"
	"gioui.org/io/input"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/unit"
)

// SnapshotOptions controls what happens before the snapshots are taken.
type SnapshotOptions struct {
	Gen     int           // tokens to generate first
	Train   time.Duration // run training (from the Training tab) this long
	RLSteps int           // lexicon RL updates (from the Steering tab)
}

// Snapshot renders every tab offscreen into PNG files in dir (useful for
// documentation and for checking the GUI without a display).
func Snapshot(o Options, dir string, size image.Point, so SnapshotOptions) error {
	gen := so.Gen
	a := &App{opts: o}
	if err := a.load(); err != nil {
		return err
	}
	if a.base == nil { // only the Model tab
		return a.renderTabs(dir, size, 1)
	}
	a.startWorker()
	wait := func(done func() bool) {
		for !done() {
			a.handle(<-a.wk.out)
		}
	}
	wait(func() bool { return a.an != nil })
	if gen > 0 {
		a.startGen(gen)
		wait(func() bool { return !a.generating })
	}
	if so.Train > 0 {
		a.trn.start()
		deadline := time.Now().Add(so.Train)
		for time.Now().Before(deadline) && a.trn.alive {
			time.Sleep(100 * time.Millisecond)
			a.trn.poll()
			a.drain()
		}
		a.trn.stop()
		for a.trn.alive {
			time.Sleep(50 * time.Millisecond)
			a.trn.poll()
		}
		wait(func() bool { return len(a.wk.reqs) == 0 && len(a.wk.out) == 0 })
		a.requestAnalysis()
		a.handle(<-a.wk.out)
		fmt.Println("training:", a.trn.msg)
	}
	if so.RLSteps > 0 {
		a.str.withCorpus(a.str.startLexiconRL)
		for len(a.str.statX) < so.RLSteps {
			time.Sleep(50 * time.Millisecond)
			a.str.poll()
			if !a.str.rlBusy && a.str.corpus != nil && a.str.pending == nil && len(a.str.statX) == 0 && !a.str.loading {
				return fmt.Errorf("gui: RL did not start: %s", a.str.rlMsgText)
			}
		}
		a.str.stopRL()
		for a.str.rlBusy {
			time.Sleep(50 * time.Millisecond)
			a.str.poll()
		}
		a.drain()
		fmt.Println("rl:", a.str.rlMsgText)
	}
	// pick the strongest neuron of the last layer at the selected token
	if an := a.an; an != nil && len(an.MLP) > 0 {
		l, t := an.L-1, a.selected()
		best := 0
		for i := 0; i < an.F; i++ {
			if an.MLP[l][t*an.F+i] > an.MLP[l][t*an.F+best] {
				best = i
			}
		}
		a.neur.sel = [2]int{l, best}
	}
	return a.renderTabs(dir, size, numTabs)
}

// renderTabs writes the first n tabs as PNG files.
func (a *App) renderTabs(dir string, size image.Point, n int) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	win, err := headless.NewWindow(size.X, size.Y)
	if err != nil {
		return fmt.Errorf("gui: headless rendering unavailable: %w", err)
	}
	defer win.Release()
	var ops op.Ops
	var router input.Router
	for tab := 0; tab < n; tab++ {
		a.tab = tab
		// two frames so that widgets relying on the previous frame settle
		for i := 0; i < 2; i++ {
			ops.Reset()
			gtx := layout.Context{Ops: &ops, Metric: unit.Metric{PxPerDp: 1, PxPerSp: 1},
				Constraints: layout.Exact(size), Now: time.Now(), Source: router.Source()}
			a.layout(gtx)
			router.Frame(&ops)
			if err := win.Frame(&ops); err != nil {
				return err
			}
		}
		img := image.NewRGBA(image.Rectangle{Max: size})
		if err := win.Screenshot(img); err != nil {
			return err
		}
		path := filepath.Join(dir, fmt.Sprintf("%d-%s.png", tab+1, tabNames[tab]))
		f, err := os.Create(path)
		if err != nil {
			return err
		}
		if err := png.Encode(f, img); err != nil {
			f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}
		fmt.Println("wrote", path)
	}
	return nil
}
