package gui

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"sort"

	"gioui.org/io/event"
	"gioui.org/io/pointer"
	"gioui.org/layout"
	"gioui.org/op/clip"
	"gioui.org/unit"
)

type stripTag struct{ layer int }

type neuronTab struct {
	a       *App
	tags    []stripTag
	hover   [2]int // layer, neuron (-1 if none)
	sel     [2]int
	hoverAt int // token position of the hovered strip row
}

func (n *neuronTab) init(a *App) {
	n.a = a
	n.tags = make([]stripTag, a.cfg.Layers)
	for i := range n.tags {
		n.tags[i].layer = i
	}
	n.hover = [2]int{-1, -1}
	n.sel = [2]int{-1, -1}
}

// activation of neuron (l,i) at token t
func (n *neuronTab) act(l, i, t int) float32 {
	an := n.a.an
	return an.MLP[l][t*an.F+i]
}

func (n *neuronTab) chipColor(t int) color.NRGBA {
	an := n.a.an
	l, i := n.sel[0], n.sel[1]
	if an == nil || l < 0 || l >= len(an.MLP) {
		return colPanel
	}
	var mx float32 = 1e-6
	for tt := 0; tt < an.T; tt++ {
		mx = max(mx, float32(math.Abs(float64(n.act(l, i, tt)))))
	}
	return divColor(n.act(l, i, t) / mx)
}

func (n *neuronTab) legend() string {
	if n.sel[0] < 0 {
		return "Click a neuron in a layer strip below to colour the tokens by its activation (red = positive, blue = negative)."
	}
	return fmt.Sprintf("Tokens coloured by neuron #%d of layer %d (red = positive, blue = negative). "+
		"Neurons often respond to recognisable features: a word class, a position, a topic.", n.sel[1], n.sel[0]+1)
}

func (n *neuronTab) layout(gtx layout.Context) layout.Dimensions {
	a := n.a
	an := a.an
	if an == nil || len(an.MLP) == 0 {
		return layout.Dimensions{}
	}
	th := a.th
	sel := a.selected()
	return layout.Flex{}.Layout(gtx,
		layout.Flexed(0.64, func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				ws := []layout.FlexChild{
					layout.Rigid(title(th, fmt.Sprintf("MLP neurons for token «%s»", an.Strs[sel]))),
					layout.Rigid(hint(th, fmt.Sprintf("Each strip shows the %d hidden neurons (GELU outputs) of one layer's MLP "+
						"for the selected token, scaled per layer. Hover to read values, click to select a neuron.", an.F))),
				}
				for l := 0; l < an.L; l++ {
					l := l
					ws = append(ws, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						return n.strip(gtx, l, sel)
					}))
				}
				ws = append(ws, spacer(6), layout.Rigid(func(gtx layout.Context) layout.Dimensions {
					var s string
					if n.hover[0] >= 0 {
						s = fmt.Sprintf("layer %d neuron #%d = %.3f", n.hover[0]+1, n.hover[1], n.act(n.hover[0], n.hover[1], sel))
					} else {
						s = "hover over a strip"
					}
					return label(th, 13, s, colMuted).Layout(gtx)
				}))
				if n.sel[0] >= 0 {
					ws = append(ws, spacer(8), layout.Rigid(n.topTokens))
				}
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
			})
		}),
		spacer(8),
		layout.Flexed(0.36, func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				return n.residual(gtx, sel)
			})
		}),
	)
}

func (n *neuronTab) strip(gtx layout.Context, l, t int) layout.Dimensions {
	an := n.a.an
	F := an.F
	h := gtx.Dp(22)
	lw := gtx.Dp(70)
	w := gtx.Constraints.Max.X - lw
	// image of the activations
	var mx float32 = 1e-6
	row := an.MLP[l][t*F : t*F+F]
	for _, v := range row {
		mx = max(mx, float32(math.Abs(float64(v))))
	}
	img := image.NewRGBA(image.Rect(0, 0, F, 1))
	for i, v := range row {
		img.Set(i, 0, divColor(v/mx))
	}
	label(n.a.th, 12, fmt.Sprintf("layer %d", l+1), colMuted).Layout(gtx)
	pop := offsetClip(gtx, image.Pt(lw, 0), image.Pt(w, h))
	heatImage(gtx, img, image.Pt(w, h))
	strokeRect(gtx, image.Rect(0, 0, w, h), 1, colBorder)
	if n.sel[0] == l {
		x := int(float32(n.sel[1]) * float32(w) / float32(F))
		fillRect(gtx, image.Rect(x, 0, x+max(2, w/F), h), colAccent2)
	}
	// pointer input
	tag := &n.tags[l]
	area := clip.Rect{Max: image.Pt(w, h)}.Push(gtx.Ops)
	event.Op(gtx.Ops, tag)
	area.Pop()
	for {
		ev, ok := gtx.Event(pointer.Filter{Target: tag, Kinds: pointer.Move | pointer.Press | pointer.Leave | pointer.Enter})
		if !ok {
			break
		}
		pe, ok := ev.(pointer.Event)
		if !ok {
			continue
		}
		i := int(pe.Position.X / float32(w) * float32(F))
		i = max(0, min(F-1, i))
		switch pe.Kind {
		case pointer.Move, pointer.Enter:
			n.hover = [2]int{l, i}
		case pointer.Leave:
			n.hover = [2]int{-1, -1}
		case pointer.Press:
			n.sel = [2]int{l, i}
		}
	}
	pop()
	return layout.Inset{Bottom: unit.Dp(4)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		return layout.Dimensions{Size: image.Pt(lw+w, h)}
	})
}

func (n *neuronTab) topTokens(gtx layout.Context) layout.Dimensions {
	an := n.a.an
	l, i := n.sel[0], n.sel[1]
	type ta struct {
		t int
		v float32
	}
	var xs []ta
	for t := 0; t < an.T; t++ {
		xs = append(xs, ta{t, n.act(l, i, t)})
	}
	sort.Slice(xs, func(a, b int) bool { return xs[a].v > xs[b].v })
	var mx float32 = 1e-6
	for _, x := range xs {
		mx = max(mx, float32(math.Abs(float64(x.v))))
	}
	var rows []barRow
	for _, x := range xs[:min(8, len(xs))] {
		rows = append(rows, barRow{Label: fmt.Sprintf("%d: %s", x.t, an.Strs[x.t]), Value: x.v / mx, Text: fmt.Sprintf("%.3f", x.v), Color: colBad})
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(title(n.a.th, fmt.Sprintf("Tokens activating neuron #%d of layer %d most", i, l+1))),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return barChart(gtx, n.a.th, rows, gtx.Dp(160)) }),
	)
}

// residual shows how big each block's contribution to the residual
// stream is for the selected token.
func (n *neuronTab) residual(gtx layout.Context, t int) layout.Dimensions {
	an := n.a.an
	th := n.a.th
	var mx float32 = 1e-6
	for l := 0; l <= an.L; l++ {
		mx = max(mx, an.ResidNorm[l][t])
	}
	for l := 0; l < an.L; l++ {
		mx = max(mx, an.AttNorm[l][t], an.MLPNorm[l][t])
	}
	var rows []barRow
	rows = append(rows, barRow{Label: "embedding", Value: an.ResidNorm[0][t] / mx, Text: fmt.Sprintf("%.2f", an.ResidNorm[0][t]), Color: colMuted})
	for l := 0; l < an.L; l++ {
		rows = append(rows,
			barRow{Label: fmt.Sprintf("L%d attention", l+1), Value: an.AttNorm[l][t] / mx, Text: fmt.Sprintf("+%.2f", an.AttNorm[l][t]), Color: colAccent},
			barRow{Label: fmt.Sprintf("L%d MLP", l+1), Value: an.MLPNorm[l][t] / mx, Text: fmt.Sprintf("+%.2f", an.MLPNorm[l][t]), Color: colAccent2},
			barRow{Label: fmt.Sprintf("residual after L%d", l+1), Value: an.ResidNorm[l+1][t] / mx, Text: fmt.Sprintf("%.2f", an.ResidNorm[l+1][t]), Color: colMuted},
		)
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(title(th, "Residual stream")),
		layout.Rigid(hint(th, "Every block reads the residual stream and adds its output back. Bars show vector "+
			"lengths (L2 norm): what attention and the MLP write, and the running total.")),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return barChart(gtx, th, rows, gtx.Dp(140)) }),
	)
}
