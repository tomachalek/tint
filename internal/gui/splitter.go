package gui

import (
	"image"
	"math"

	"gioui.org/io/event"
	"gioui.org/io/pointer"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/op/clip"
	"gioui.org/unit"
)

// hSplitter is a horizontal bar that can be dragged up and down to change
// the height of the widget above it.
type hSplitter struct {
	size int // current height (px) of the resized widget; 0 = default
	// Pointer positions are relative to the bar, which moves during a drag.
	// Adding top, the bar's own position, makes them absolute.
	top      int     // position of the bar in the last frame
	grabY    float32 // absolute pointer position when the drag started
	grabSize int     // size when the drag started
	drag     bool
	hover    bool
}

// Layout draws the bar and applies drag events to s.size, clamped to
// [minPx, maxPx]. top is where the bar is drawn in this frame: the actual
// height of what is above it.
func (s *hSplitter) Layout(gtx layout.Context, top, minPx, maxPx int) layout.Dimensions {
	w, h := gtx.Constraints.Max.X, gtx.Dp(unit.Dp(10))
	area := clip.Rect{Max: image.Pt(w, h)}.Push(gtx.Ops)
	pointer.CursorRowResize.Add(gtx.Ops)
	event.Op(gtx.Ops, s)
	area.Pop()
	oldSize := s.size
	for {
		ev, ok := gtx.Event(pointer.Filter{Target: s,
			Kinds: pointer.Press | pointer.Drag | pointer.Release | pointer.Cancel | pointer.Enter | pointer.Leave})
		if !ok {
			break
		}
		pe, ok := ev.(pointer.Event)
		if !ok {
			continue
		}
		switch pe.Kind {
		case pointer.Enter:
			s.hover = true
		case pointer.Leave:
			s.hover = false
		case pointer.Press:
			s.drag, s.grabY, s.grabSize = true, float32(s.top)+pe.Position.Y, s.size
		case pointer.Drag:
			if s.drag {
				// events refer to the previous frame, hence the old s.top
				s.size = s.grabSize + int(math.Round(float64(float32(s.top)+pe.Position.Y-s.grabY)))
			}
		case pointer.Release, pointer.Cancel:
			s.drag = false
		}
	}
	if maxPx < minPx {
		maxPx = minPx
	}
	s.size = max(minPx, min(maxPx, s.size))
	s.top = top
	if s.size != oldSize {
		// the widget above was already laid out with the old size
		gtx.Execute(op.InvalidateCmd{})
	}

	// grip: a thin line, highlighted while hovered or dragged
	c, t := colBorder, gtx.Dp(1)
	if s.hover || s.drag {
		c, t = colAccent, gtx.Dp(3)
	}
	mid := h / 2
	fillRect(gtx, image.Rect(0, mid-t/2, w, mid-t/2+t), c)
	gw := gtx.Dp(40)
	fillRect(gtx, image.Rect(w/2-gw/2, mid-gtx.Dp(2), w/2+gw/2, mid+gtx.Dp(2)), c)
	return layout.Dimensions{Size: image.Pt(w, h)}
}
