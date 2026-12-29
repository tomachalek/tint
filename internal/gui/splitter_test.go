package gui

import (
	"image"
	"path/filepath"
	"testing"
	"time"

	"gioui.org/f32"
	"gioui.org/io/input"
	"gioui.org/io/pointer"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/unit"
)

// Dragging the bar below the prompt must follow the mouse exactly, however
// many mouse events arrive per frame.
func TestPromptSplitterDrag(t *testing.T) {
	pkg := filepath.Join(t.TempDir(), "m.tint")
	writePackage(t, pkg, 1, 2, "Nové auto")
	a := &App{opts: Options{Checkpoint: pkg}}
	if err := a.load(); err != nil {
		t.Fatal(err)
	}
	a.startWorker()
	var ops op.Ops
	var router input.Router
	frame := func() {
		ops.Reset()
		a.layout(layout.Context{Ops: &ops, Metric: unit.Metric{PxPerDp: 1, PxPerSp: 1},
			Constraints: layout.Exact(image.Pt(1200, 900)), Now: time.Now(), Source: router.Source()})
		router.Frame(&ops)
	}
	mouse := func(k pointer.Kind, y float32) {
		e := pointer.Event{Kind: k, Source: pointer.Mouse, Position: f32.Pt(300, y)}
		if k != pointer.Release && (k == pointer.Press || a.promptSplit.drag) {
			e.Buttons = pointer.ButtonPrimary
		}
		router.Queue(e)
	}
	s := &a.promptSplit
	frame()
	s.size = 200 // well above the height of the sliders next to the editor
	frame()
	y := float32(100)
	for ; !s.hover && y < 800; y += 4 { // find the bar
		mouse(pointer.Move, y)
		frame()
	}
	mouse(pointer.Press, y)
	frame()
	if !s.drag {
		t.Fatal("the bar was not grabbed")
	}
	start := s.size
	check := func(dy int) {
		t.Helper()
		if s.size != start+dy {
			t.Fatalf("mouse moved by %d, bar by %d", dy, s.size-start)
		}
	}
	// one event per frame, several per frame, and frames without events
	for _, per := range []int{1, 3} {
		for dy := 0; dy <= 60; dy += 6 {
			for i := per - 1; i >= 0; i-- {
				mouse(pointer.Move, y+float32(dy-i))
			}
			frame()
			check(dy)
		}
		frame()
		check(60)
	}
	// up into the range where the sliders keep the panel from shrinking, and back
	for _, dy := range []int{-60, -120, -140, -141, -140, -100, 0, 40} {
		mouse(pointer.Move, y+float32(dy))
		frame()
		frame()
		check(dy)
	}
	mouse(pointer.Release, y+40)
	frame()
	check(40)
}
