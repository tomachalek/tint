package gui

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"sort"

	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/unit"

	"tint/internal/kern"
)

// qkvRow is the attention calculation between the selected (query) token
// and one key token, for one head.
type qkvRow struct {
	Pos    int     // position of the key token
	Dot    float32 // q·k
	Scaled float32 // q·k / sqrt(head size)
	Weight float32 // softmax of Scaled over all visible tokens
	Passed float32 // length (L2 norm) of Weight * value
}

// qkvRows repeats the attention calculation of head h in layer l for the
// query position q, one row per visible token, in text order. outNorm is the
// length of the head's output, the sum of the weighted values. The weights are
// computed here because Att is all zeros for a disabled head.
func (an *Analysis) qkvRows(l, h, q int) (rows []qkvRow, outNorm float32) {
	C, C3, hs := an.C, 3*an.C, an.C/an.H
	// same layout as in model.attentionForward; part: 0 = q, 1 = k, 2 = v
	vec := func(pos, part int) []float32 {
		o := pos*C3 + part*C + h*hs
		return an.QKV[l][o : o+hs]
	}
	rows = make([]qkvRow, q+1)
	weights := make([]float32, q+1)
	scale := float32(1 / math.Sqrt(float64(hs)))
	for k := range rows {
		d := kern.Dot(vec(q, 0), vec(k, 1))
		rows[k] = qkvRow{Pos: k, Dot: d, Scaled: d * scale}
		weights[k] = d * scale
	}
	softmaxInPlace(weights)
	out := make([]float32, hs)
	for k, w := range weights {
		v := vec(k, 2)
		rows[k].Weight = w
		rows[k].Passed = w * l2norm(v)
		kern.Axpy(w, v, out)
	}
	return rows, l2norm(out)
}

func l2norm(x []float32) float32 {
	return float32(math.Sqrt(float64(kern.Dot(x, x))))
}

// qkvMaxRows limits the table; the remaining tokens are summed up in one line.
const qkvMaxRows = 12

// qkvView is what the panel shows, cached until the selection changes.
type qkvView struct {
	an      *Analysis
	l, h, q int
	rows    []qkvRow // highest weight first
	expSum  float64  // sum of e^Scaled, the softmax denominator
	outNorm float32
}

func (t *attentionTab) qkvView() *qkvView {
	an, q := t.a.an, t.a.selected()
	if v := t.qkv; v != nil && v.an == an && v.l == t.layer && v.h == t.head && v.q == q {
		return v
	}
	v := &qkvView{an: an, l: t.layer, h: t.head, q: q}
	v.rows, v.outNorm = an.qkvRows(v.l, v.h, q)
	for _, r := range v.rows {
		v.expSum += math.Exp(float64(r.Scaled))
	}
	sort.SliceStable(v.rows, func(i, j int) bool { return v.rows[i].Weight > v.rows[j].Weight })
	t.qkv = v
	return v
}

func (t *attentionTab) qkvPanel(gtx layout.Context) layout.Dimensions {
	th, an, v := t.a.th, t.a.an, t.qkvView()
	hs := an.C / an.H
	return panel(gtx, func(gtx layout.Context) layout.Dimensions {
		gtx.Constraints.Min.X = gtx.Constraints.Max.X
		ch := []layout.FlexChild{
			layout.Rigid(title(th, fmt.Sprintf("Query, key, value — how “%s” gathers information (layer %d, head %d)",
				an.Strs[v.q], v.l+1, v.h+1))),
			layout.Rigid(hint(th, fmt.Sprintf("In this head, every token's state is turned into three vectors of %d numbers: "+
				"a query (“what am I looking for?”), a key (“what do I contain?”) and a value (“what do I pass on if chosen?”). "+
				"The questions are only a metaphor; the model learns the numbers in training. "+
				"The selected token's query is compared with the key of each token up to and including itself:", hs))),
			spacer(4),
			layout.Rigid(func(gtx layout.Context) layout.Dimensions { return t.qkvTable(gtx, v) }),
			spacer(6),
		}
		top := v.rows[0]
		ch = append(ch, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			l := label(th, 13, fmt.Sprintf("Top row, “%s”:  %.2f / √%d = %.2f   →   e^%.2f / %.4g = %s     (%.4g = sum of e^score over all %d visible tokens)",
				an.Strs[top.Pos], top.Dot, hs, top.Scaled, top.Scaled, v.expSum, percent(top.Weight), v.expSum, len(v.rows)), colText)
			l.MaxLines = 0
			return layout.Inset{Bottom: unit.Dp(4)}.Layout(gtx, l.Layout)
		}))
		ch = append(ch, layout.Rigid(hint(th, fmt.Sprintf("The head's output is the sum of all the weighted values; its length here is %.3f. "+
			"It can be shorter than the lengths in column 4 added up, because values can partly cancel out. "+
			"Query and key only decide how much is passed on, the value decides what: a token with a high weight but a short value passes on little. "+
			"Later tokens are missing because a token cannot see the future (causal mask).", v.outNorm))))
		if t.mask[v.l][v.h] {
			ch = append(ch, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				return label(th, 13, "This head is disabled: the table shows what it would do, but its output is discarded.", colBad).Layout(gtx)
			}))
		}
		return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ch...)
	})
}

func percent(w float32) string {
	if w < 0.001 {
		return "<0.1%"
	}
	return fmt.Sprintf("%.1f%%", 100*w)
}

func (t *attentionTab) qkvTable(gtx layout.Context, v *qkvView) layout.Dimensions {
	th, an := t.a.th, t.a.an
	w, rowH := gtx.Constraints.Max.X, gtx.Dp(20)
	// left edges of the columns, as fractions of the width
	var x [6]int
	for i, f := range [...]float32{0, 0.16, 0.30, 0.46, 0.73, 1} {
		x[i] = int(f * float32(w))
	}
	y := 0
	text := func(col, dx int, s string, size unit.Sp, c color.NRGBA) {
		width := x[col+1] - x[col] - dx - gtx.Dp(6)
		if width <= 0 {
			return
		}
		g := gtx
		g.Constraints = layout.Constraints{Max: image.Pt(width, rowH)}
		off := op.Offset(image.Pt(x[col]+dx, y)).Push(gtx.Ops)
		label(th, size, s, c).Layout(g)
		off.Pop()
	}
	bar := func(col int, frac float32, s string, c color.NRGBA) {
		full := x[col+1] - x[col] - gtx.Dp(64)
		bw := max(1, int(float32(full)*clamp01(frac)))
		fillRect(gtx, image.Rect(x[col], y+gtx.Dp(3), x[col]+bw, y+rowH-gtx.Dp(3)), c)
		text(col, bw+gtx.Dp(4), s, 12, colMuted)
	}

	for i, s := range []string{"key token", "1. match: q·k", fmt.Sprintf("2. score: q·k / √%d", an.C/an.H),
		"3. weight: softmax of the scores", "4. passed on: length of weight × value"} {
		text(i, 0, s, 12, colMuted)
	}
	y += rowH
	fillRect(gtx, image.Rect(0, y-1, w, y), colBorder)

	shown := v.rows[:min(len(v.rows), qkvMaxRows)]
	var maxPassed float32
	for _, r := range shown {
		maxPassed = max(maxPassed, r.Passed)
	}
	for _, r := range shown {
		name := fmt.Sprintf("%s  (%d)", an.Strs[r.Pos], r.Pos+1)
		if r.Pos == v.q {
			name = fmt.Sprintf("%s  (itself)", an.Strs[r.Pos])
		}
		text(0, 0, name, 13, colText)
		text(1, 0, fmt.Sprintf("%.2f", r.Dot), 13, colText)
		text(2, 0, fmt.Sprintf("%.2f", r.Scaled), 13, colText)
		bar(3, r.Weight, percent(r.Weight), colAccent)
		var frac float32
		if maxPassed > 0 {
			frac = r.Passed / maxPassed
		}
		bar(4, frac, fmt.Sprintf("%.3f", r.Passed), colAccent2)
		y += rowH
	}
	if rest := v.rows[len(shown):]; len(rest) > 0 {
		var sum float32
		for _, r := range rest {
			sum += r.Weight
		}
		text(0, 0, fmt.Sprintf("… %d more", len(rest)), 12, colMuted)
		text(3, 0, "together "+percent(sum), 12, colMuted)
		y += rowH
	}
	return layout.Dimensions{Size: image.Pt(w, y)}
}
