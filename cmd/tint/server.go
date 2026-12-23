package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"tint/internal/server"
)

func cmdServer(args []string) error {
	fs := flag.NewFlagSet("server", flag.ExitOnError)
	ckpt := fs.String("m", "model.ckpt", "checkpoint")
	dataDir := fs.String("data", "", "data directory (default: the one stored in the checkpoint)")
	addr := fs.String("addr", "127.0.0.1:8080", "listen address (\":8080\" = all interfaces; there is no authentication)")
	steerFile := fs.String("steer", "", "steering vector file (from tint steer)")
	alpha := fs.Float64("alpha", 4, "default steering strength")
	maxTokens := fs.Int("max-tokens", 1000, "maximum number of tokens per request")
	cors := fs.String("cors", "*", "web page origin allowed to call the server (* = any, empty = same origin only)")
	threadsFlag(fs)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: tint server [flags]

Streams generated text as server-sent events:
  curl -N localhost:8080/generate --json '{"prompt": "Starý pán", "n": 50}'`)
		fs.PrintDefaults()
	}
	fs.Parse(args)
	m, tok, ck, err := loadModel(*ckpt, *dataDir)
	if err != nil {
		return err
	}
	o := server.Options{Name: filepath.Base(*ckpt), Step: ck.Step, Alpha: float32(*alpha), MaxTokens: *maxTokens, CORS: *cors}
	if *steerFile != "" {
		if o.Steer, err = loadSteerVec(*steerFile); err != nil {
			return err
		}
	}
	h, err := server.New(m, tok, o)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	srv := &http.Server{
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		// Ctrl-C also cancels the running generations
		BaseContext: func(net.Listener) context.Context { return ctx },
	}
	fmt.Printf("serving %s on http://%s\n", *ckpt, ln.Addr())
	errc := make(chan error, 1)
	go func() { errc <- srv.Serve(ln) }()
	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}
	stop() // a second Ctrl-C kills the process
	fmt.Println("shutting down")
	sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(sctx); err != nil && !errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	return nil
}
