package gui

import (
	"image"

	"gioui.org/io/event"
	"gioui.org/io/pointer"
	"gioui.org/layout"
	"gioui.org/op/clip"
	"gioui.org/unit"
)

// hSplitter is a horizontal bar that can be dragged up and down to change
// the height of the widget above it.
type hSplitter struct {
	size  int     // current height (px) of the resized widget; 0 = default
	grabY float32 // pointer position within the bar when the drag started
	drag  bool
	hover bool
}

// Layout draws the bar and applies drag events to s.size, clamped to
// [minPx, maxPx].
func (s *hSplitter) Layout(gtx layout.Context, minPx, maxPx int) layout.Dimensions {
	w, h := gtx.Constraints.Max.X, gtx.Dp(unit.Dp(10))
	area := clip.Rect{Max: image.Pt(w, h)}.Push(gtx.Ops)
	pointer.CursorRowResize.Add(gtx.Ops)
	event.Op(gtx.Ops, s)
	area.Pop()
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
			s.drag, s.grabY = true, pe.Position.Y
		case pointer.Drag:
			if s.drag {
				// the bar moves with the size, so the offset from the grab
				// point is exactly the size change still to apply
				s.size += int(pe.Position.Y - s.grabY)
			}
		case pointer.Release, pointer.Cancel:
			s.drag = false
		}
	}
	if maxPx < minPx {
		maxPx = minPx
	}
	s.size = max(minPx, min(maxPx, s.size))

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
