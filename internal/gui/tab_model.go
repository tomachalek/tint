package gui

import (
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/unit"
	"gioui.org/widget"
	"gioui.org/widget/material"

	"tint/internal/bpe"
	"tint/internal/data"
	"tint/internal/modelpkg"
)

// modelTab shows the loaded model and loads another one.
type modelTab struct {
	a *App

	// file selector
	dir        string // absolute path of the directory shown
	entries    []fileEntry
	sel        string // path of the selected file ("" = none)
	pathEd     widget.Editor
	list       widget.List
	btnUp      widget.Clickable
	btnRefresh widget.Clickable
	btnLoad    widget.Clickable

	loading    string // path being loaded ("" = none)
	ch         chan openResult
	msg        string
	msgIsError bool
	// discard is the path the user was warned about: loading it again
	// throws away unsaved RL weights
	discard string
}

type fileEntry struct {
	name  string
	path  string
	dir   bool
	size  int64
	mtime time.Time
	click widget.Clickable
}

type openResult struct {
	path string
	lm   *openedModel
	err  error
}

func (t *modelTab) init(a *App) {
	t.a = a
	t.ch = make(chan openResult, 1)
	t.list.Axis = layout.Vertical
	t.pathEd.SingleLine, t.pathEd.Submit = true, true
	dir := "."
	if a.opts.Checkpoint != "" {
		dir = filepath.Dir(a.opts.Checkpoint)
	}
	t.open(dir)
}

func (t *modelTab) say(isError bool, format string, args ...any) {
	t.msg, t.msgIsError = fmt.Sprintf(format, args...), isError
}

// open shows a directory; on failure the current one stays.
func (t *modelTab) open(dir string) {
	dir, err := filepath.Abs(dir)
	if err == nil {
		var es []fileEntry
		if es, err = listPackages(dir); err == nil {
			t.dir, t.entries, t.sel, t.discard = dir, es, "", ""
			t.list.Position = layout.Position{}
			t.pathEd.SetText(dir)
			t.msg = ""
			return
		}
	}
	t.say(true, "%v", err)
}

// listPackages returns the subdirectories and the .tint files of dir,
// directories first. Hidden files are left out.
func listPackages(dir string) ([]fileEntry, error) {
	des, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []fileEntry
	for _, de := range des {
		name := de.Name()
		isPkg := strings.EqualFold(filepath.Ext(name), modelpkg.Ext)
		if strings.HasPrefix(name, ".") || !isPkg && de.Type().IsRegular() {
			continue
		}
		path := filepath.Join(dir, name)
		st, err := os.Stat(path) // follows symlinks
		if err != nil || !st.IsDir() && !(isPkg && st.Mode().IsRegular()) {
			continue
		}
		out = append(out, fileEntry{name: name, path: path, dir: st.IsDir(), size: st.Size(), mtime: st.ModTime()})
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].dir && !out[j].dir })
	return out, nil
}

// blocked tells why the model cannot be replaced now ("" = it can).
func (t *modelTab) blocked() string {
	switch {
	case t.a.trn.running():
		return "Training is running; stop it in the Training tab before loading another model."
	case t.a.str.rlRunning():
		return "Reinforcement learning is running; stop it in the Steering tab before loading another model."
	}
	return ""
}

// load reads a package in the background; poll then switches to it.
func (t *modelTab) load(path string) {
	if t.loading != "" {
		return
	}
	if s := t.blocked(); s != "" {
		t.say(true, "%s", s)
		return
	}
	if t.a.str.unsaved && t.discard != path {
		t.discard = path
		t.say(true, "The weights changed by reinforcement learning are not saved (see the Steering tab). Load again to discard them.")
		return
	}
	t.loading = path
	t.say(false, "loading %s…", path)
	dataDir, a := t.a.dataDir, t.a
	go func() {
		r := openResult{path: path}
		if modelpkg.IsPackage(path) {
			r.lm, r.err = openModel(path, "")
		} else if _, err := os.Stat(path); err != nil {
			r.err = err
		} else {
			r.err = errors.New("not a model package")
		}
		if r.err == nil && dataDir != "" { // the -data directory still helps if it fits this model
			if tok, err := bpe.Load(filepath.Join(dataDir, data.TokenizerFile)); err == nil && tok.Hash() == r.lm.Tok.Hash() {
				r.lm.DataDir = dataDir
			}
		}
		t.ch <- r
		a.wake()
	}()
}

// poll switches to a model that has finished loading.
func (t *modelTab) poll() {
	select {
	case r := <-t.ch:
		t.loading = ""
		if r.err != nil {
			t.say(true, "cannot load %s: %v", r.path, r.err)
			return
		}
		if s := t.blocked(); s != "" { // started while the file was being read
			t.say(true, "%s", s)
			return
		}
		t.discard = ""
		t.a.apply(r.lm)
		t.a.startWorker()
		t.say(false, "loaded %s", r.path)
	default:
	}
}

func (t *modelTab) update(gtx layout.Context) {
	for {
		ev, ok := t.pathEd.Update(gtx)
		if !ok {
			break
		}
		if ev, ok := ev.(widget.SubmitEvent); ok {
			p := expandHome(strings.TrimSpace(ev.Text))
			if st, err := os.Stat(p); err == nil && !st.IsDir() {
				t.load(p)
			} else {
				t.open(p)
			}
		}
	}
	if t.btnUp.Clicked(gtx) {
		t.open(filepath.Dir(t.dir))
	}
	if t.btnRefresh.Clicked(gtx) {
		t.open(t.dir)
	}
	if t.btnLoad.Clicked(gtx) {
		if t.sel == "" {
			t.say(true, "Select a %s file first.", modelpkg.Ext)
		} else {
			t.load(t.sel)
		}
	}
	for i := range t.entries {
		e := &t.entries[i]
		for {
			c, ok := e.click.Update(gtx)
			if !ok {
				break
			}
			if e.dir {
				t.open(e.path)
				return // the entries have changed
			}
			t.sel = e.path
			if c.NumClicks == 2 {
				t.load(e.path)
			}
		}
	}
}

func expandHome(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return home + p[1:]
		}
	}
	return p
}

func (t *modelTab) layout(gtx layout.Context) layout.Dimensions {
	t.update(gtx)
	if t.a.base == nil {
		return panel(gtx, t.layoutSelector)
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return panel(gtx, t.layoutInfo) }),
		spacer(8),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return panel(gtx, t.layoutSelector) }),
	)
}

func (t *modelTab) layoutSelector(gtx layout.Context) layout.Dimensions {
	th := t.a.th
	gtx.Constraints.Min.X = gtx.Constraints.Max.X
	head, intro := "Load a model", "No model is loaded. Choose a model package ("+modelpkg.Ext+" file) to start: double-click it, or select it and press Load."
	if t.a.base != nil {
		head = "Load a different model"
		intro = "Double-click a " + modelpkg.Ext + " file, or select it and press Load. Steering vectors and charts of the current model are dropped."
	}
	ws := []layout.FlexChild{
		layout.Rigid(title(th, head)),
		layout.Rigid(hint(th, intro)),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
				layout.Rigid(btn(th, &t.btnUp, "Up")),
				layout.Rigid(btn(th, &t.btnRefresh, "Refresh")),
				layout.Flexed(1, editorBox(th, &t.pathEd, "directory or file, then Enter")),
			)
		}),
		spacer(4),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			h := gtx.Dp(300)
			gtx.Constraints = layout.Exact(image.Pt(gtx.Constraints.Max.X, h))
			if len(t.entries) == 0 {
				layout.UniformInset(unit.Dp(8)).Layout(gtx, label(th, 13, "No folders or "+modelpkg.Ext+" files here.", colMuted).Layout)
			} else {
				material.List(th, &t.list).Layout(gtx, len(t.entries), t.layoutEntry)
			}
			strokeRect(gtx, image.Rectangle{Max: gtx.Constraints.Max}, 1, colBorder)
			return layout.Dimensions{Size: gtx.Constraints.Max}
		}),
		spacer(6),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			gtx.Constraints.Min.X = 0
			return btn(th, &t.btnLoad, "Load")(gtx)
		}),
	}
	if t.msg != "" {
		c := colAccent
		if t.msgIsError {
			c = colBad
		}
		ws = append(ws, spacer(4), layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			l := label(th, 13, t.msg, c)
			l.MaxLines = 0
			return l.Layout(gtx)
		}))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
}

func (t *modelTab) layoutEntry(gtx layout.Context, i int) layout.Dimensions {
	th, e := t.a.th, &t.entries[i]
	return e.click.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		size := image.Pt(gtx.Constraints.Max.X, gtx.Dp(24))
		switch {
		case e.path == t.sel:
			fillRect(gtx, image.Rectangle{Max: size}, rgba(0x1f6fd1, 0x30))
		case e.click.Hovered():
			fillRect(gtx, image.Rectangle{Max: size}, rgba(0x1f6fd1, 0x10))
		}
		name, c, info := e.name, colText, ""
		if e.dir {
			name, c = e.name+"/", colMuted
		} else {
			info = fmt.Sprintf("%s · %s", humanBytes(e.size), e.mtime.Format("2006-01-02 15:04"))
		}
		at := func(x, w int, l material.LabelStyle) {
			g := gtx
			g.Constraints = layout.Constraints{Max: image.Pt(max(w, 0), size.Y)}
			defer op.Offset(image.Pt(x, gtx.Dp(3))).Push(gtx.Ops).Pop()
			l.Layout(g)
		}
		infoW := gtx.Dp(200)
		at(gtx.Dp(8), size.X-infoW-gtx.Dp(16), label(th, 14, name, c))
		at(size.X-infoW, infoW, label(th, 12, info, colMuted))
		return layout.Dimensions{Size: size}
	})
}

func humanBytes(n int64) string {
	switch {
	case n >= 1e9:
		return fmt.Sprintf("%.1f GB", float64(n)/1e9)
	case n >= 1e6:
		return fmt.Sprintf("%.0f MB", float64(n)/1e6)
	}
	return fmt.Sprintf("%.0f kB", float64(n)/1e3)
}

// info lists the facts about the current model as (name, value) pairs.
func (t *modelTab) info() [][2]string {
	a, c := t.a, t.a.cfg
	path := a.opts.Checkpoint
	if abs, err := filepath.Abs(path); err == nil {
		path = abs
	}
	kind := "checkpoint"
	if a.pkg != nil {
		kind = "model package"
	}
	if a.fileSize > 0 {
		kind += ", " + humanBytes(a.fileSize)
	} else {
		kind = "not saved yet (untrained model)"
	}
	rows := [][2]string{
		{"File", path + "  (" + kind + ")"},
		{"Size", fmt.Sprintf("%s parameters", humanInt(c.NumParams()))},
		{"Architecture", fmt.Sprintf("%d layers × %d heads (%d numbers per head) · dim %d · %d MLP neurons per layer",
			c.Layers, c.Heads, c.HeadDim(), c.Dim, c.FFN)},
		{"Context", fmt.Sprintf("%d tokens", c.Ctx)},
		{"Vocabulary", fmt.Sprintf("%d tokens (tokenizer %.12s)", c.Vocab, a.tok.Hash())},
		{"Training steps", fmt.Sprint(a.ck.Step)},
	}
	if a.opts.DataDir != "" {
		rows = append(rows, [2]string{"Data directory", a.opts.DataDir})
	}
	if a.pkg == nil {
		return rows
	}
	m := &a.pkg.Manifest
	if m.Created != "" {
		rows = append(rows, [2]string{"Created", m.Created})
	}
	if m.Source != "" {
		rows = append(rows, [2]string{"Packed from", m.Source})
	}
	var ds []string
	d := m.Defaults
	if d.Temperature != nil {
		ds = append(ds, fmt.Sprintf("temperature %g", *d.Temperature))
	}
	if d.TopK != nil {
		ds = append(ds, fmt.Sprintf("top-k %d", *d.TopK))
	}
	if d.RepeatPenalty != nil {
		ds = append(ds, fmt.Sprintf("repeat penalty %g", *d.RepeatPenalty))
	}
	if d.NoRepeat != nil {
		ds = append(ds, fmt.Sprintf("no-repeat n-gram %d", *d.NoRepeat))
	}
	if len(ds) > 0 {
		rows = append(rows, [2]string{"Recommended", strings.Join(ds, " · ")})
	}
	first := func(i int, name string) string { // name only the first row of a group
		if i > 0 {
			return ""
		}
		return name
	}
	for i, s := range m.Steer {
		v := fmt.Sprintf("%s (after layer %d", s.Name, s.Layer+1)
		if s.Alpha != 0 {
			v += fmt.Sprintf(", α %g", s.Alpha)
		}
		v += ")"
		if s.Description != "" {
			v += ": " + s.Description
		}
		rows = append(rows, [2]string{first(i, "Steering vectors"), v})
	}
	for i, p := range m.Prompts {
		rows = append(rows, [2]string{first(i, "Example prompts"), strings.ReplaceAll(strings.TrimSpace(p), "\n", " ¶ ")})
	}
	return rows
}

func (t *modelTab) layoutInfo(gtx layout.Context) layout.Dimensions {
	a, th := t.a, t.a.th
	gtx.Constraints.Min.X = gtx.Constraints.Max.X
	name, desc := filepath.Base(a.opts.Checkpoint), ""
	if a.pkg != nil {
		if a.pkg.Manifest.Name != "" {
			name = a.pkg.Manifest.Name
		}
		desc = a.pkg.Manifest.Description
	}
	ws := []layout.FlexChild{layout.Rigid(title(th, name))}
	if desc != "" {
		ws = append(ws, layout.Rigid(hint(th, desc)))
	}
	for _, r := range t.info() {
		ws = append(ws, layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Inset{Top: unit.Dp(3)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{}.Layout(gtx,
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						gtx.Constraints.Min.X = gtx.Dp(130)
						return label(th, 13, r[0], colMuted).Layout(gtx)
					}),
					layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
						l := label(th, 13, r[1], colText)
						l.MaxLines = 0
						return l.Layout(gtx)
					}),
				)
			})
		}))
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx, ws...)
}
