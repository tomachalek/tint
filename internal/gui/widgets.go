package gui

import (
	"fmt"
	"image"
	"image/color"
	"math"

	"gioui.org/f32"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/op/clip"
	"gioui.org/op/paint"
	"gioui.org/text"
	"gioui.org/unit"
	"gioui.org/widget"
	"gioui.org/widget/material"

	"tint/internal/model"
)

var (
	colBg      = color.NRGBA{0xfa, 0xfa, 0xfa, 0xff}
	colPanel   = color.NRGBA{0xff, 0xff, 0xff, 0xff}
	colBorder  = color.NRGBA{0xdd, 0xdd, 0xdd, 0xff}
	colText    = color.NRGBA{0x22, 0x22, 0x22, 0xff}
	colMuted   = color.NRGBA{0x77, 0x77, 0x77, 0xff}
	colAccent  = color.NRGBA{0x1f, 0x6f, 0xd1, 0xff}
	colAccent2 = color.NRGBA{0xe0, 0x6c, 0x1a, 0xff}
	colGood    = color.NRGBA{0x2e, 0x9e, 0x4f, 0xff}
	colBad     = color.NRGBA{0xc8, 0x3c, 0x3c, 0xff}
	colSel     = color.NRGBA{0x1f, 0x6f, 0xd1, 0xff}
)

func lerp(a, b uint8, t float32) uint8 { return uint8(float32(a) + (float32(b)-float32(a))*t) }

func mix(a, b color.NRGBA, t float32) color.NRGBA {
	t = clamp01(t)
	return color.NRGBA{lerp(a.R, b.R, t), lerp(a.G, b.G, t), lerp(a.B, b.B, t), 0xff}
}

func clamp01(t float32) float32 {
	if t < 0 {
		return 0
	}
	if t > 1 {
		return 1
	}
	return t
}

// seqColor maps [0,1] to white -> deep blue.
func seqColor(t float32) color.NRGBA {
	t = clamp01(t)
	if t < 0.5 {
		return mix(color.NRGBA{0xff, 0xff, 0xff, 0xff}, color.NRGBA{0x6b, 0xae, 0xd6, 0xff}, t*2)
	}
	return mix(color.NRGBA{0x6b, 0xae, 0xd6, 0xff}, color.NRGBA{0x08, 0x30, 0x6b, 0xff}, (t-0.5)*2)
}

// divColor maps [-1,1] to blue -> white -> red.
func divColor(t float32) color.NRGBA {
	if t < 0 {
		return mix(color.NRGBA{0xff, 0xff, 0xff, 0xff}, color.NRGBA{0x21, 0x66, 0xac, 0xff}, -t)
	}
	return mix(color.NRGBA{0xff, 0xff, 0xff, 0xff}, color.NRGBA{0xb2, 0x18, 0x2b, 0xff}, t)
}

// surpColor maps surprisal in bits to green (predictable) -> yellow -> red.
func surpColor(bits float32) color.NRGBA {
	t := clamp01(bits / 12)
	if t < 0.5 {
		return mix(color.NRGBA{0xd9, 0xf0, 0xd3, 0xff}, color.NRGBA{0xfe, 0xe0, 0x8b, 0xff}, t*2)
	}
	return mix(color.NRGBA{0xfe, 0xe0, 0x8b, 0xff}, color.NRGBA{0xf4, 0x6d, 0x43, 0xff}, (t-0.5)*2)
}

// textOn returns black or white text colour for a background.
func textOn(bg color.NRGBA) color.NRGBA {
	l := 0.299*float32(bg.R) + 0.587*float32(bg.G) + 0.114*float32(bg.B)
	if l < 140 {
		return color.NRGBA{0xff, 0xff, 0xff, 0xff}
	}
	return color.NRGBA{0x11, 0x11, 0x11, 0xff}
}

func fillRect(gtx layout.Context, r image.Rectangle, c color.NRGBA) {
	paint.FillShape(gtx.Ops, c, clip.Rect(r).Op())
}

func strokeRect(gtx layout.Context, r image.Rectangle, w int, c color.NRGBA) {
	fillRect(gtx, image.Rect(r.Min.X, r.Min.Y, r.Max.X, r.Min.Y+w), c)
	fillRect(gtx, image.Rect(r.Min.X, r.Max.Y-w, r.Max.X, r.Max.Y), c)
	fillRect(gtx, image.Rect(r.Min.X, r.Min.Y, r.Min.X+w, r.Max.Y), c)
	fillRect(gtx, image.Rect(r.Max.X-w, r.Min.Y, r.Max.X, r.Max.Y), c)
}

// panel draws a white box with a border around w.
func panel(gtx layout.Context, w layout.Widget) layout.Dimensions {
	m := op.Record(gtx.Ops)
	dims := layout.UniformInset(unit.Dp(8)).Layout(gtx, w)
	call := m.Stop()
	r := image.Rectangle{Max: dims.Size}
	fillRect(gtx, r, colPanel)
	strokeRect(gtx, r, 1, colBorder)
	call.Add(gtx.Ops)
	return dims
}

func label(th *material.Theme, size unit.Sp, txt string, c color.NRGBA) material.LabelStyle {
	l := material.Label(th, size, txt)
	l.Color = c
	l.MaxLines = 1
	return l
}

func title(th *material.Theme, txt string) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		l := material.Label(th, 15, txt)
		l.Font.Weight = 600
		return layout.Inset{Bottom: unit.Dp(4)}.Layout(gtx, l.Layout)
	}
}

func hint(th *material.Theme, txt string) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		l := material.Label(th, 12, txt)
		l.Color = colMuted
		return layout.Inset{Bottom: unit.Dp(4)}.Layout(gtx, l.Layout)
	}
}

// heatImage paints img scaled (nearest neighbour) into a size x size box.
func heatImage(gtx layout.Context, img *image.RGBA, size image.Point) layout.Dimensions {
	if img == nil || img.Bounds().Dx() == 0 {
		return layout.Dimensions{Size: size}
	}
	io := paint.NewImageOp(img)
	io.Filter = paint.FilterNearest
	b := img.Bounds()
	sx := float32(size.X) / float32(b.Dx())
	sy := float32(size.Y) / float32(b.Dy())
	defer clip.Rect{Max: size}.Push(gtx.Ops).Pop()
	defer op.Affine(f32.AffineId().Scale(f32.Point{}, f32.Pt(sx, sy))).Push(gtx.Ops).Pop()
	io.Add(gtx.Ops)
	paint.PaintOp{}.Add(gtx.Ops)
	return layout.Dimensions{Size: size}
}

// attImage renders a T x T attention matrix (rows = queries).
func attImage(att []float32, T int, gamma float64) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, T, T))
	for q := 0; q < T; q++ {
		for k := 0; k < T; k++ {
			var c color.NRGBA
			if k > q {
				c = color.NRGBA{0xf0, 0xf0, 0xf0, 0xff}
			} else {
				c = seqColor(float32(math.Pow(float64(att[q*T+k]), gamma)))
			}
			img.Set(k, q, c)
		}
	}
	return img
}

// tokenChips lays out tokens as wrapped coloured chips. colors(i) gives a
// chip background; sel marks selected chips. It returns the dimensions;
// clicks/hover are read from the clickables.
type tokenChips struct {
	clicks []widget.Clickable
}

func (tc *tokenChips) ensure(n int) {
	if len(tc.clicks) < n {
		tc.clicks = append(tc.clicks, make([]widget.Clickable, n-len(tc.clicks))...)
	}
}

func (tc *tokenChips) Layout(gtx layout.Context, th *material.Theme, strs []string, bg func(i int) color.NRGBA, outline func(i int) bool) layout.Dimensions {
	tc.ensure(len(strs))
	maxW := gtx.Constraints.Max.X
	x, y, lineH := 0, 0, 0
	gap := gtx.Dp(3)
	for i, s := range strs {
		cgtx := gtx
		cgtx.Constraints.Min = image.Point{}
		m := op.Record(gtx.Ops)
		c := bg(i)
		dims := tc.clicks[i].Layout(cgtx, func(gtx layout.Context) layout.Dimensions {
			lm := op.Record(gtx.Ops)
			l := label(th, 14, s, textOn(c))
			d := layout.Inset{Left: unit.Dp(3), Right: unit.Dp(3), Top: unit.Dp(1), Bottom: unit.Dp(1)}.Layout(gtx, l.Layout)
			lc := lm.Stop()
			r := image.Rectangle{Max: d.Size}
			fillRect(gtx, r, c)
			if outline(i) {
				strokeRect(gtx, r, gtx.Dp(2), colSel)
			} else if tc.clicks[i].Hovered() {
				strokeRect(gtx, r, 1, colAccent2)
			}
			lc.Add(gtx.Ops)
			return d
		})
		call := m.Stop()
		if x > 0 && x+dims.Size.X > maxW {
			x = 0
			y += lineH + gap
			lineH = 0
		}
		st := op.Offset(image.Pt(x, y)).Push(gtx.Ops)
		call.Add(gtx.Ops)
		st.Pop()
		x += dims.Size.X + gap
		lineH = max(lineH, dims.Size.Y)
	}
	return layout.Dimensions{Size: image.Pt(maxW, y+lineH)}
}

// barRow is one entry of a horizontal bar chart.
type barRow struct {
	Label string
	Value float32 // in [0,1]
	Text  string  // value text
	Color color.NRGBA
}

func barChart(gtx layout.Context, th *material.Theme, rows []barRow, labelW int) layout.Dimensions {
	var children []layout.FlexChild
	for _, r := range rows {
		r := r
		children = append(children, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			h := gtx.Dp(18)
			w := gtx.Constraints.Max.X
			barMax := w - labelW - gtx.Dp(60)
			l := label(th, 13, r.Label, color.NRGBA{0x22, 0x22, 0x22, 0xff})
			lg := gtx
			lg.Constraints = layout.Exact(image.Pt(labelW, h))
			st := clip.Rect{Max: image.Pt(labelW, h)}.Push(gtx.Ops)
			l.Layout(lg)
			st.Pop()
			bw := int(float32(barMax) * clamp01(r.Value))
			fillRect(gtx, image.Rect(labelW, gtx.Dp(3), labelW+max(bw, 1), h-gtx.Dp(3)), r.Color)
			off := op.Offset(image.Pt(labelW+bw+gtx.Dp(4), 0)).Push(gtx.Ops)
			label(th, 12, r.Text, colMuted).Layout(gtx)
			off.Pop()
			return layout.Dimensions{Size: image.Pt(w, h)}
		}))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, children...)
}

// series is one line of a line chart.
type series struct {
	Name  string
	X, Y  []float32
	Color color.NRGBA
	Dots  bool
}

// lineChart draws series in a box of the given height with auto-scaled
// axes (y can be log-free; NaN points are skipped).
func lineChart(gtx layout.Context, th *material.Theme, height int, ss []series) layout.Dimensions {
	w := gtx.Constraints.Max.X
	size := image.Pt(w, height)
	fillRect(gtx, image.Rectangle{Max: size}, colPanel)
	strokeRect(gtx, image.Rectangle{Max: size}, 1, colBorder)
	xmin, xmax := float32(math.Inf(1)), float32(math.Inf(-1))
	ymin, ymax := xmin, xmax
	for _, s := range ss {
		for i := range s.Y {
			if math.IsNaN(float64(s.Y[i])) {
				continue
			}
			xmin, xmax = min(xmin, s.X[i]), max(xmax, s.X[i])
			ymin, ymax = min(ymin, s.Y[i]), max(ymax, s.Y[i])
		}
	}
	if xmin > xmax {
		label(th, 12, "no data yet", colMuted).Layout(gtx)
		return layout.Dimensions{Size: size}
	}
	if xmax == xmin {
		xmax = xmin + 1
	}
	if ymax == ymin {
		ymax, ymin = ymax+0.5, ymin-0.5
	}
	pad := float32(gtx.Dp(36))
	px := func(x float32) float32 { return pad + (x-xmin)/(xmax-xmin)*(float32(w)-pad-8) }
	py := func(y float32) float32 { return 8 + (ymax-y)/(ymax-ymin)*(float32(height)-16-14) }
	for _, yv := range []float32{ymin, (ymin + ymax) / 2, ymax} {
		fillRect(gtx, image.Rect(int(pad), int(py(yv)), w-8, int(py(yv))+1), color.NRGBA{0xee, 0xee, 0xee, 0xff})
		off := op.Offset(image.Pt(2, int(py(yv))-8)).Push(gtx.Ops)
		label(th, 10, fmt.Sprintf("%.3g", yv), colMuted).Layout(gtx)
		off.Pop()
	}
	off := op.Offset(image.Pt(int(pad), height-14)).Push(gtx.Ops)
	label(th, 10, fmt.Sprintf("%.0f", xmin), colMuted).Layout(gtx)
	off.Pop()
	off = op.Offset(image.Pt(w-gtx.Dp(50), height-14)).Push(gtx.Ops)
	label(th, 10, fmt.Sprintf("%.0f", xmax), colMuted).Layout(gtx)
	off.Pop()
	for si, s := range ss {
		var p clip.Path
		p.Begin(gtx.Ops)
		started := false
		for i := range s.Y {
			if math.IsNaN(float64(s.Y[i])) {
				continue
			}
			pt := f32.Pt(px(s.X[i]), py(s.Y[i]))
			if !started {
				p.MoveTo(pt)
				started = true
			} else {
				p.LineTo(pt)
			}
			if s.Dots {
				r := image.Rect(int(pt.X)-2, int(pt.Y)-2, int(pt.X)+3, int(pt.Y)+3)
				defer func(r image.Rectangle, c color.NRGBA) { fillRect(gtx, r, c) }(r, s.Color)
			}
		}
		paint.FillShape(gtx.Ops, s.Color, clip.Stroke{Path: p.End(), Width: float32(gtx.Dp(1.5))}.Op())
		// legend
		off := op.Offset(image.Pt(int(pad)+8+si*gtx.Dp(110), 4)).Push(gtx.Ops)
		fillRect(gtx, image.Rect(0, gtx.Dp(6), gtx.Dp(12), gtx.Dp(9)), s.Color)
		o2 := op.Offset(image.Pt(gtx.Dp(16), 0)).Push(gtx.Ops)
		label(th, 11, s.Name, colMuted).Layout(gtx)
		o2.Pop()
		off.Pop()
	}
	return layout.Dimensions{Size: size}
}

// sliderRow is a labelled slider mapping widget.Float [0,1] to [lo,hi].
type sliderRow struct {
	f      widget.Float
	lo, hi float32
	// fmtFn formats the value for display (optional).
	fmtFn func(float32) string
}

func newSlider(lo, hi, v float32) *sliderRow {
	s := &sliderRow{lo: lo, hi: hi}
	s.Set(v)
	return s
}

func (s *sliderRow) Value() float32 { return s.lo + s.f.Value*(s.hi-s.lo) }
func (s *sliderRow) Set(v float32)  { s.f.Value = clamp01((v - s.lo) / (s.hi - s.lo)) }

func (s *sliderRow) Layout(gtx layout.Context, th *material.Theme, name, format string) layout.Dimensions {
	return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			gtx.Constraints.Min.X = gtx.Dp(110)
			return label(th, 13, name, color.NRGBA{0x22, 0x22, 0x22, 0xff}).Layout(gtx)
		}),
		layout.Flexed(1, material.Slider(th, &s.f).Layout),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			gtx.Constraints.Min.X = gtx.Dp(50)
			txt := fmt.Sprintf(format, s.Value())
			if s.fmtFn != nil {
				txt = s.fmtFn(s.Value())
			}
			l := label(th, 13, txt, colMuted)
			l.Alignment = text.End
			return l.Layout(gtx)
		}),
	)
}

func btn(th *material.Theme, c *widget.Clickable, txt string) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		b := material.Button(th, c, txt)
		b.TextSize = 13
		b.Inset = layout.Inset{Top: unit.Dp(6), Bottom: unit.Dp(6), Left: unit.Dp(10), Right: unit.Dp(10)}
		return layout.Inset{Right: unit.Dp(6)}.Layout(gtx, b.Layout)
	}
}

func toggleBtn(th *material.Theme, c *widget.Clickable, txt string, on bool) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		b := material.Button(th, c, txt)
		b.TextSize = 13
		b.Inset = layout.Inset{Top: unit.Dp(4), Bottom: unit.Dp(4), Left: unit.Dp(8), Right: unit.Dp(8)}
		if !on {
			b.Background = color.NRGBA{0xe4, 0xe4, 0xe4, 0xff}
			b.Color = color.NRGBA{0x22, 0x22, 0x22, 0xff}
		}
		return layout.Inset{Right: unit.Dp(4), Bottom: unit.Dp(4)}.Layout(gtx, b.Layout)
	}
}

func spacer(dp unit.Dp) layout.FlexChild {
	return layout.Rigid(layout.Spacer{Width: dp, Height: dp}.Layout)
}

// rowWrap lays out widgets left to right, wrapping when out of space.
func rowWrap(gtx layout.Context, ws ...layout.Widget) layout.Dimensions {
	maxW := gtx.Constraints.Max.X
	x, y, lineH := 0, 0, 0
	for _, w := range ws {
		cg := gtx
		cg.Constraints.Min = image.Point{}
		m := op.Record(gtx.Ops)
		d := w(cg)
		call := m.Stop()
		if x > 0 && x+d.Size.X > maxW {
			x, y, lineH = 0, y+lineH, 0
		}
		st := op.Offset(image.Pt(x, y)).Push(gtx.Ops)
		call.Add(gtx.Ops)
		st.Pop()
		x += d.Size.X
		lineH = max(lineH, d.Size.Y)
	}
	return layout.Dimensions{Size: image.Pt(maxW, y+lineH)}
}

type candidate = model.Candidate

// offsetClip translates and clips subsequent drawing; call the returned
// function to undo both.
func offsetClip(gtx layout.Context, off, size image.Point) func() {
	t := op.Offset(off).Push(gtx.Ops)
	c := clip.Rect{Max: size}.Push(gtx.Ops)
	return func() {
		c.Pop()
		t.Pop()
	}
}

func rgba(hex uint32, alpha uint8) color.NRGBA {
	return color.NRGBA{uint8(hex >> 16), uint8(hex >> 8), uint8(hex), alpha}
}

// image0 is a w x h rectangle at vertical offset y.
func image0(w, h, y int) image.Rectangle { return image.Rect(0, y, w, y+h) }
