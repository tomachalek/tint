package gui

import (
	"context"
	"fmt"
	"math"
	"time"

	"gioui.org/layout"
	"gioui.org/widget"
	"gioui.org/widget/material"

	"tint/internal/train"
)

type trainTab struct {
	a        *App
	t        *train.Trainer
	cancel   context.CancelFunc
	ch       chan train.Metrics
	done     chan error
	alive    bool
	steps    *sliderRow
	lr       *sliderRow
	batch    *sliderRow
	btnStart widget.Clickable
	btnPause widget.Clickable
	btnStop  widget.Clickable
	btnSave  widget.Clickable
	live     widget.Bool
	lastSnap time.Time

	xs, loss, smooth []float32
	valX, val        []float32
	tpsX, tps        []float32
	last             train.Metrics
	sample           string
	sampleStep       int
	msg              string
}

func (t *trainTab) init(a *App) {
	t.a = a
	t.steps = newSlider(2, 5, 4) // log10 steps
	t.steps.fmtFn = func(v float32) string { return humanInt(int(math.Pow(10, float64(v)))) }
	t.lr = newSlider(-4, -2, -3) // log10 lr
	t.lr.fmtFn = func(v float32) string { return fmt.Sprintf("%.1e", math.Pow(10, float64(v))) }
	t.batch = newSlider(1, 64, 16)
	t.live.Value = true
}

func (t *trainTab) running() bool { return t.alive }

func (t *trainTab) stop() {
	if t.cancel != nil {
		t.cancel()
	}
}

func (t *trainTab) start() {
	a := t.a
	steps := int(math.Pow(10, float64(t.steps.Value())))
	if t.t == nil {
		if a.pkg != nil {
			t.msg = "packages are for running models; to train, use a checkpoint (or: tint train -init model.tint -data DIR)"
			return
		}
		o := train.Options{DataDir: a.opts.DataDir, Checkpoint: a.opts.Checkpoint, Resume: true, Preset: a.opts.Preset,
			Steps: steps, LR: float32(math.Pow(10, float64(t.lr.Value()))), Batch: int(t.batch.Value()),
			SamplePrompt: "", EvalEvery: 100, SampleEvery: 200, SaveEvery: 1000}
		tr, err := train.New(o)
		if err != nil {
			t.msg = "error: " + err.Error()
			return
		}
		if tr.Model.Cfg != a.cfg {
			t.msg = "error: checkpoint config differs from the model shown"
			return
		}
		t.t = tr
		t.msg = fmt.Sprintf("training %s (starting at step %d)", a.opts.Checkpoint, tr.Step)
	} else {
		t.t.Opts.Steps = max(steps, t.t.Step+1)
	}
	t.t.Unpause()
	ctx, cancel := context.WithCancel(context.Background())
	t.cancel = cancel
	t.ch = make(chan train.Metrics, 4096)
	t.done = make(chan error, 1)
	t.alive = true
	tr := t.t
	go func() {
		err := tr.Run(ctx, func(m train.Metrics) {
			select {
			case t.ch <- m:
			default:
			}
		})
		t.done <- err
		a.wake()
	}()
}

// poll drains metrics (called every frame on the GUI goroutine).
func (t *trainTab) poll() {
	if t.ch == nil {
		return
	}
	for {
		select {
		case m := <-t.ch:
			t.add(m)
			continue
		default:
		}
		break
	}
	if t.alive {
		select {
		case err := <-t.done:
			t.alive = false
			for len(t.ch) > 0 {
				t.add(<-t.ch)
			}
			if err != nil {
				t.msg = "training stopped: " + err.Error()
			} else {
				t.msg = fmt.Sprintf("training stopped at step %d; checkpoint saved to %s", t.t.Step, t.a.opts.Checkpoint)
			}
			snap := t.t.Snapshot()
			t.a.base = snap
			t.a.setModel(snap.Clone())
		default:
		}
	}
	if t.alive && t.live.Value && time.Since(t.lastSnap) > 2*time.Second && !t.t.Paused() {
		t.lastSnap = time.Now()
		t.a.setModel(t.t.Snapshot())
	}
}

func (t *trainTab) add(m train.Metrics) {
	t.last = m
	x := float32(m.Step)
	t.xs = append(t.xs, x)
	t.loss = append(t.loss, m.Loss)
	s := m.Loss
	if n := len(t.smooth); n > 0 {
		s = 0.95*t.smooth[n-1] + 0.05*m.Loss
	}
	t.smooth = append(t.smooth, s)
	if !math.IsNaN(float64(m.ValLoss)) {
		t.valX = append(t.valX, x)
		t.val = append(t.val, m.ValLoss)
	}
	if m.Step%10 == 0 {
		t.tpsX = append(t.tpsX, x)
		t.tps = append(t.tps, float32(m.TokPerSec))
	}
	if m.Sample != "" {
		t.sample = m.Sample
		t.sampleStep = m.Step
	}
	// keep the charts light: thin out old points
	if len(t.xs) > 4000 {
		t.xs, t.loss, t.smooth = thin(t.xs), thin(t.loss), thin(t.smooth)
	}
}

func thin(xs []float32) []float32 {
	out := xs[:0]
	for i := 0; i < len(xs); i += 2 {
		out = append(out, xs[i])
	}
	return out
}

func (t *trainTab) layout(gtx layout.Context) layout.Dimensions {
	a := t.a
	th := a.th
	if t.btnStart.Clicked(gtx) && !t.alive {
		t.start()
	}
	if t.btnPause.Clicked(gtx) && t.alive {
		if t.t.Paused() {
			t.t.Unpause()
		} else {
			t.t.Pause()
		}
	}
	if t.btnStop.Clicked(gtx) && t.alive {
		t.stop()
	}
	if t.btnSave.Clicked(gtx) && t.t != nil {
		if err := t.t.Save(a.opts.Checkpoint); err != nil {
			t.msg = "save failed: " + err.Error()
		} else {
			t.msg = "saved " + a.opts.Checkpoint
		}
	}
	pauseTxt := "Pause"
	if t.t != nil && t.t.Paused() {
		pauseTxt = "Resume"
	}
	m := t.last
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(title(th, "Training")),
					layout.Rigid(hint(th, fmt.Sprintf("Data: %s · checkpoint: %s. The model learns to predict the next token "+
						"of random %d-token windows from the corpus (cross-entropy loss, AdamW).", a.opts.DataDir, a.opts.Checkpoint, a.cfg.Ctx))),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return t.steps.Layout(gtx, th, "total steps", "")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return t.lr.Layout(gtx, th, "learning rate", "")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return t.batch.Layout(gtx, th, "batch", "%.0f")
					}),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
							layout.Rigid(btn(th, &t.btnStart, "Start")),
							layout.Rigid(btn(th, &t.btnPause, pauseTxt)),
							layout.Rigid(btn(th, &t.btnStop, "Stop")),
							layout.Rigid(btn(th, &t.btnSave, "Save checkpoint")),
							layout.Rigid(material.CheckBox(th, &t.live, "update the visualisations live").Layout),
						)
					}),
					layout.Rigid(hint(th, "Learning rate and batch apply when a run is created; total steps can be raised and training restarted.")),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						if t.msg == "" {
							return layout.Dimensions{}
						}
						return label(th, 13, t.msg, colAccent).Layout(gtx)
					}),
				)
			})
		}),
		spacer(8),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				status := "not started"
				if m.Step > 0 {
					eta := ""
					if m.TokPerSec > 0 && m.Steps > m.Step {
						left := time.Duration(float64(m.Steps-m.Step) * float64(t.batchSize()*t.a.cfg.Ctx) / m.TokPerSec * float64(time.Second))
						eta = " · ETA " + left.Truncate(time.Second).String()
					}
					status = fmt.Sprintf("step %d/%d · loss %.3f · lr %.2e · |grad| %.2f · %.0f tokens/s · %s elapsed%s",
						m.Step, m.Steps, m.Loss, m.LR, m.GradNorm, m.TokPerSec, m.Elapsed.Truncate(time.Second), eta)
					if n := len(t.val); n > 0 {
						status += fmt.Sprintf(" · val loss %.3f (perplexity %.1f)", t.val[n-1], math.Exp(float64(t.val[n-1])))
					}
				}
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(title(th, "Loss")),
					layout.Rigid(hint(th, "Cross-entropy in nats: ln(vocab) ≈ "+fmt.Sprintf("%.1f", math.Log(float64(a.cfg.Vocab)))+
						" means guessing; for real text a tiny model becomes readable around 3.5 or lower.")),
					layout.Rigid(label(th, 13, status, colMuted).Layout),
					spacer(4),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return lineChart(gtx, th, gtx.Dp(240), []series{
							{Name: "train", X: t.xs, Y: t.loss, Color: rgba(0x1f6fd1, 0x40)},
							{Name: "train (smoothed)", X: t.xs, Y: t.smooth, Color: colAccent},
							{Name: "validation", X: t.valX, Y: t.val, Color: colAccent2, Dots: true},
						})
					}),
					spacer(6),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return lineChart(gtx, th, gtx.Dp(110), []series{
							{Name: "tokens/s", X: t.tpsX, Y: t.tps, Color: colGood},
						})
					}),
				)
			})
		}),
		spacer(8),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				s := t.sample
				if s == "" {
					s = "(samples appear every 200 steps)"
				}
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(title(th, fmt.Sprintf("Sample at step %d", t.sampleStep))),
					layout.Rigid(material.Body1(th, s).Layout),
				)
			})
		}),
	)
}

func (t *trainTab) batchSize() int {
	if t.t != nil {
		return t.t.Opts.Batch
	}
	return int(t.batch.Value())
}
