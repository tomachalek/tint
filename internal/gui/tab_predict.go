package gui

import (
	"fmt"
	"image"
	"math"

	"gioui.org/layout"
	"gioui.org/unit"
	"gioui.org/widget/material"
)

type predictTab struct{ a *App }

func (p *predictTab) init(a *App) { p.a = a }

func (p *predictTab) layout(gtx layout.Context) layout.Dimensions {
	a := p.a
	an := a.an
	if an == nil || len(an.Tokens) == 0 {
		return layout.Dimensions{}
	}
	sel := a.selected()
	return layout.Flex{}.Layout(gtx,
		layout.Flexed(0.45, func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				return p.layoutNext(gtx, sel)
			})
		}),
		spacer(8),
		layout.Flexed(0.55, func(gtx layout.Context) layout.Dimensions {
			return panel(gtx, func(gtx layout.Context) layout.Dimensions {
				return p.layoutLens(gtx, sel)
			})
		}),
	)
}

func (p *predictTab) layoutNext(gtx layout.Context, sel int) layout.Dimensions {
	a := p.a
	an := a.an
	th := a.th
	var actual int32 = -1
	if sel+1 < len(an.Tokens) {
		actual = an.Tokens[sel+1]
	}
	var rows []barRow
	inTop := false
	top := an.Top[sel]
	maxP := float32(1e-9)
	for _, c := range top {
		maxP = max(maxP, c.Prob)
	}
	for _, c := range top {
		col := colAccent
		if c.ID == actual {
			col = colAccent2
			inTop = true
		}
		rows = append(rows, barRow{Label: TokenDisplay(a.tok, c.ID), Value: c.Prob / maxP, Text: fmt.Sprintf("%.1f%%", 100*c.Prob), Color: col})
	}
	ws := []layout.FlexChild{
		layout.Rigid(title(th, fmt.Sprintf("Next token after «%s»", an.Strs[sel]))),
		layout.Rigid(hint(th, "The model's probability distribution for the following token. "+
			"Generation samples from it (temperature reshapes it, top-k cuts the tail).")),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return barChart(gtx, th, rows, gtx.Dp(120))
		}),
	}
	if actual >= 0 {
		s := an.Surprisal[sel+1]
		msg := fmt.Sprintf("Actual next token «%s»: p = %.2f%%, surprise %.1f bits", an.Strs[sel+1], 100*math.Exp2(-float64(s)), s)
		if !inTop {
			msg += " (not in the top list)"
		}
		ws = append(ws, spacer(6), layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return label(th, 13, msg, colAccent2).Layout(gtx)
		}))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
}

// layoutLens shows what the residual stream "predicts" after each layer.
func (p *predictTab) layoutLens(gtx layout.Context, sel int) layout.Dimensions {
	a := p.a
	an := a.an
	th := a.th
	ws := []layout.FlexChild{
		layout.Rigid(title(th, "Logit lens: the prediction forming layer by layer")),
		layout.Rigid(hint(th, "Decoding the residual stream with the output layer after each block shows how the "+
			"prediction is refined. Early layers often just echo the current token.")),
	}
	for l := 0; l <= an.L; l++ {
		l := l
		name := "embedding"
		if l > 0 && l < an.L {
			name = fmt.Sprintf("after layer %d", l)
		} else if l == an.L {
			name = fmt.Sprintf("after layer %d (output)", l)
		}
		ws = append(ws, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Inset{Bottom: unit.Dp(3)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						gtx.Constraints.Min.X = gtx.Dp(150)
						gtx.Constraints.Max.X = gtx.Dp(150)
						return label(th, 13, name, colMuted).Layout(gtx)
					}),
					layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
						return lensCells(gtx, th, a, an.Lens[l][sel])
					}),
				)
			})
		}))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
}

func lensCells(gtx layout.Context, th *material.Theme, a *App, cs []candidate) layout.Dimensions {
	n := len(cs)
	if n == 0 {
		return layout.Dimensions{}
	}
	gap := gtx.Dp(3)
	w := (gtx.Constraints.Max.X - gap*(n-1)) / n
	h := gtx.Dp(22)
	for i, c := range cs {
		x := i * (w + gap)
		bg := seqColor(float32(math.Sqrt(float64(c.Prob))))
		fillRect(gtx, image.Rect(x, 0, x+w, h), bg)
		txt := fmt.Sprintf("%s %.0f%%", TokenDisplay(a.tok, c.ID), 100*c.Prob)
		cg := gtx
		cg.Constraints = layout.Exact(image.Pt(w-gtx.Dp(6), h))
		st := offsetClip(gtx, image.Pt(x+gtx.Dp(3), gtx.Dp(2)), image.Pt(w-gtx.Dp(6), h))
		label(th, 12, txt, textOn(bg)).Layout(cg)
		st()
	}
	return layout.Dimensions{Size: image.Pt(gtx.Constraints.Max.X, h)}
}
