package gui

import (
	"fmt"
	"image"
	"image/color"
	"math"

	"gioui.org/f32"
	"gioui.org/layout"
	"gioui.org/op/clip"
	"gioui.org/op/paint"
	"gioui.org/unit"
	"gioui.org/widget"
)

type attentionTab struct {
	a          *App
	layer      int
	head       int
	layerBtns  []widget.Clickable
	headBtns   []widget.Clickable
	grid       []widget.Clickable
	btnAblate  widget.Clickable
	btnClearAb widget.Clickable
	mask       [][]bool
	imgs       map[[2]int]*image.RGBA
	imgFor     *Analysis
	qkv        *qkvView
}

func (t *attentionTab) init(a *App) {
	t.a = a
	L, H := a.cfg.Layers, a.cfg.Heads
	t.layerBtns = make([]widget.Clickable, L)
	t.headBtns = make([]widget.Clickable, H)
	t.grid = make([]widget.Clickable, L*H)
	t.mask = make([][]bool, L)
	for l := range t.mask {
		t.mask[l] = make([]bool, H)
	}
}

func (t *attentionTab) invalidate() { t.imgs, t.qkv = nil, nil }

func (t *attentionTab) maskCopy() [][]bool {
	out := make([][]bool, len(t.mask))
	for l := range t.mask {
		out[l] = append([]bool(nil), t.mask[l]...)
	}
	return out
}

func (t *attentionTab) numMasked() int {
	n := 0
	for _, row := range t.mask {
		for _, m := range row {
			if m {
				n++
			}
		}
	}
	return n
}

func (t *attentionTab) img(l, h int) *image.RGBA {
	an := t.a.an
	if t.imgs == nil || t.imgFor != an {
		t.imgs = map[[2]int]*image.RGBA{}
		t.imgFor = an
	}
	k := [2]int{l, h}
	if im, ok := t.imgs[k]; ok {
		return im
	}
	im := attImage(an.Att[l][h], an.T, 0.5)
	t.imgs[k] = im
	return im
}

// attention weights of the selected query position in the selected head
func (t *attentionTab) row() []float32 {
	an := t.a.an
	q := t.a.selected()
	if an == nil || q < 0 || t.layer >= len(an.Att) {
		return nil
	}
	return an.Att[t.layer][t.head][q*an.T : q*an.T+an.T]
}

func (t *attentionTab) chipColor(i int) color.NRGBA {
	r := t.row()
	if r == nil {
		return colPanel
	}
	if i > t.a.selected() {
		return color.NRGBA{0xf4, 0xf4, 0xf4, 0xff}
	}
	return seqColor(float32(math.Sqrt(float64(r[i]))))
}

func (t *attentionTab) legend() string {
	return fmt.Sprintf("Layer %d, head %d: how strongly the selected token (outlined) attends to each earlier token "+
		"(darker = more). Click a token to change the query.", t.layer+1, t.head+1)
}

func (t *attentionTab) update(gtx layout.Context) {
	for i := range t.layerBtns {
		if t.layerBtns[i].Clicked(gtx) {
			t.layer = i
		}
	}
	for i := range t.headBtns {
		if t.headBtns[i].Clicked(gtx) {
			t.head = i
		}
	}
	H := len(t.headBtns)
	for i := range t.grid {
		if t.grid[i].Clicked(gtx) {
			t.layer, t.head = i/H, i%H
		}
	}
	if t.btnAblate.Clicked(gtx) {
		t.mask[t.layer][t.head] = !t.mask[t.layer][t.head]
		t.a.pushSteer()
		t.a.requestAnalysis()
	}
	if t.btnClearAb.Clicked(gtx) && t.numMasked() > 0 {
		for _, row := range t.mask {
			clear(row)
		}
		t.a.pushSteer()
		t.a.requestAnalysis()
	}
}

func (t *attentionTab) layout(gtx layout.Context) layout.Dimensions {
	t.update(gtx)
	a := t.a
	an := a.an
	if an == nil || len(an.Att) == 0 {
		return layout.Dimensions{}
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(t.patterns),
		spacer(8),
		layout.Rigid(t.qkvPanel),
	)
}

// patterns shows the selected head's heatmap next to the grid of all heads.
func (t *attentionTab) patterns(gtx layout.Context) layout.Dimensions {
	th := t.a.th
	return layout.Flex{}.Layout(gtx,
		layout.Flexed(0.5, func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				var lw, hw []layout.Widget
				for i := range t.layerBtns {
					lw = append(lw, toggleBtn(th, &t.layerBtns[i], fmt.Sprintf("L%d", i+1), t.layer == i))
				}
				for i := range t.headBtns {
					name := fmt.Sprintf("H%d", i+1)
					if t.mask[t.layer][i] {
						name += "×"
					}
					hw = append(hw, toggleBtn(th, &t.headBtns[i], name, t.head == i))
				}
				ablTxt := "Disable this head"
				if t.mask[t.layer][t.head] {
					ablTxt = "Re-enable this head"
				}
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(title(th, fmt.Sprintf("Attention pattern — layer %d, head %d", t.layer+1, t.head+1))),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions { return rowWrap(gtx, lw...) }),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions { return rowWrap(gtx, hw...) }),
					layout.Rigid(hint(th, "Row = query token (who is looking), column = key token (who is looked at). "+
						"Each row sums to 1; the upper triangle is masked because a token cannot see the future.")),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return t.bigHeatmap(gtx)
					}),
					spacer(6),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return layout.Flex{}.Layout(gtx,
							layout.Rigid(btn(th, &t.btnAblate, ablTxt)),
							layout.Rigid(btn(th, &t.btnClearAb, "Enable all heads")),
						)
					}),
					layout.Rigid(hint(th, "Disabling a head (ablation) removes its output; watch how predictions and surprise change.")),
				)
			})
		}),
		spacer(8),
		layout.Flexed(0.5, func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(title(th, "All heads")),
					layout.Rigid(hint(th, "Rows are layers, columns heads. Typical patterns: diagonal (attend to self), "+
						"sub-diagonal (previous token), vertical stripes (a fixed token such as the start).")),
					layout.Rigid(t.headGrid),
				)
			})
		}),
	)
}

func (t *attentionTab) bigHeatmap(gtx layout.Context) layout.Dimensions {
	an := t.a.an
	size := min(gtx.Constraints.Max.X, gtx.Dp(460))
	sz := image.Pt(size, size)
	heatImage(gtx, t.img(t.layer, t.head), sz)
	// highlight the selected query row
	q := t.a.selected()
	cell := float32(size) / float32(an.T)
	y0 := int(float32(q) * cell)
	strokeRect(gtx, image.Rect(0, y0, size, int(float32(q+1)*cell)+1), max(1, gtx.Dp(1)), colAccent2)
	strokeRect(gtx, image.Rectangle{Max: sz}, 1, colBorder)
	// arcs over the matrix are hard to read; instead draw a strip below
	return layout.Dimensions{Size: sz}
}

func (t *attentionTab) headGrid(gtx layout.Context) layout.Dimensions {
	a := t.a
	an := a.an
	L, H := an.L, an.H
	gap := gtx.Dp(6)
	cellW := (gtx.Constraints.Max.X - gtx.Dp(30) - gap*(H-1)) / H
	cell := min(cellW, gtx.Dp(140))
	var rows []layout.FlexChild
	for l := 0; l < L; l++ {
		l := l
		rows = append(rows, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Inset{Bottom: unit.Dp(6)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
				var cols []layout.FlexChild
				cols = append(cols, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
					gtx.Constraints.Min.X = gtx.Dp(30)
					return label(a.th, 12, fmt.Sprintf("L%d", l+1), colMuted).Layout(gtx)
				}))
				for h := 0; h < H; h++ {
					h := h
					cols = append(cols, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return layout.Inset{Right: unit.Dp(6)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
							return t.grid[l*H+h].Layout(gtx, func(gtx layout.Context) layout.Dimensions {
								sz := image.Pt(cell, cell)
								heatImage(gtx, t.img(l, h), sz)
								c := colBorder
								w := 1
								if l == t.layer && h == t.head {
									c, w = colSel, gtx.Dp(2)
								}
								strokeRect(gtx, image.Rectangle{Max: sz}, w, c)
								if t.mask[l][h] {
									drawCross(gtx, sz, colBad)
								}
								return layout.Dimensions{Size: sz}
							})
						})
					}))
				}
				return layout.Flex{}.Layout(gtx, cols...)
			})
		}))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, rows...)
}

func drawCross(gtx layout.Context, sz image.Point, c color.NRGBA) {
	var p clip.Path
	p.Begin(gtx.Ops)
	p.MoveTo(f32.Pt(0, 0))
	p.LineTo(f32.Pt(float32(sz.X), float32(sz.Y)))
	p.MoveTo(f32.Pt(float32(sz.X), 0))
	p.LineTo(f32.Pt(0, float32(sz.Y)))
	paint.FillShape(gtx.Ops, c, clip.Stroke{Path: p.End(), Width: 2}.Op())
}
