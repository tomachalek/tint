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
	"syscall"
	"time"

	"tint/internal/model"
	"tint/internal/modelpkg"
	"tint/internal/server"
)

func cmdServer(args []string) error {
	fs := flag.NewFlagSet("server", flag.ExitOnError)
	ckpt := fs.String("m", "model.ckpt", "model: checkpoint or package (.tint)")
	dataDir := fs.String("data", "", "data directory (default: the one stored in the checkpoint)")
	addr := fs.String("addr", "127.0.0.1:8080", "listen address (\":8080\" = all interfaces; there is no authentication)")
	steerFile := fs.String("steer", "", "steering vector: a file (from tint steer) or the name of one in the package")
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
	l, err := modelpkg.Load(*ckpt, *dataDir)
	if err != nil {
		return err
	}
	given := flagsGiven(fs)
	o := server.Options{Name: l.Name(*ckpt), Step: l.Ckpt.Step, Alpha: float32(*alpha), MaxTokens: *maxTokens, CORS: *cors}
	if l.Pkg != nil {
		so := model.DefaultSampleOpts()
		l.SampleDefaults(&so, func(string) bool { return false })
		o.Sample = &so
	}
	if *steerFile != "" {
		var a float32
		if o.Steer, a, err = l.Steer(*steerFile); err != nil {
			return err
		}
		if a != 0 && !given("alpha") {
			o.Alpha = a
		}
	}
	h, err := server.New(l.Model, l.Tok, o)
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
