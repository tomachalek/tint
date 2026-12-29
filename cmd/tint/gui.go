//go:build !nogui

package main

import (
	"flag"
	"fmt"
	"image"
	"os"
	"strings"

	"tint/internal/gui"
)

func cmdGUI(args []string) error {
	fs := flag.NewFlagSet("gui", flag.ExitOnError)
	var o gui.Options
	fs.StringVar(&o.Checkpoint, "m", "", "model package or checkpoint (default: choose a package in the GUI; with -data: model.ckpt, created by training if missing)")
	fs.StringVar(&o.DataDir, "data", "", "data directory (default: from the checkpoint)")
	fs.StringVar(&o.Preset, "preset", "small", "model size if no checkpoint exists yet: tiny | small | base")
	fs.StringVar(&o.Prompt, "prompt", "", "initial prompt")
	threadsFlag(fs)
	steerFiles := fs.String("steer", "", "comma separated steering vector files to preload")
	snapshot := fs.String("snapshot", "", "render all tabs offscreen into PNGs in this directory and exit")
	snapHeight := fs.Int("snapshot-height", 1300, "height of the snapshots in pixels (the Attention tab is long)")
	snapGen := fs.Int("snapshot-gen", 30, "tokens to generate before taking snapshots")
	snapTrain := fs.Duration("snapshot-train", 0, "train this long before taking snapshots")
	snapRL := fs.Int("snapshot-rl", 0, "run this many lexicon RL updates before taking snapshots")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: tint gui [-m model.ckpt] [-data dir] [flags]")
		fs.PrintDefaults()
	}
	fs.Parse(args)
	if o.Checkpoint == "" && o.DataDir != "" {
		o.Checkpoint = "model.ckpt"
	}
	if *steerFiles != "" {
		o.SteerFiles = strings.Split(*steerFiles, ",")
	}
	if *snapshot != "" {
		return gui.Snapshot(o, *snapshot, image.Pt(1360, *snapHeight),
			gui.SnapshotOptions{Gen: *snapGen, Train: *snapTrain, RLSteps: *snapRL})
	}
	return gui.Run(o)
}
