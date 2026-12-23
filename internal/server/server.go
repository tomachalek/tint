// Package server exposes text generation over HTTP. Generated tokens are
// streamed as server-sent events (SSE), so a web page can show them as they
// arrive.
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"tint/internal/bpe"
	"tint/internal/model"
	"tint/internal/steer"
)

const (
	defaultN     = 100
	maxBody      = 64 << 10         // bytes of a POST body
	writeTimeout = 10 * time.Second // per event; a stalled client must not block the others
)

// Options configure a Server.
type Options struct {
	Name      string        // checkpoint name reported by /info
	Step      int           // training step reported by /info
	Steer     *steer.Vector // optional steering vector
	Alpha     float32       // default steering strength
	MaxTokens int           // upper limit of a request's n (default 1000)
	CORS      string        // Access-Control-Allow-Origin ("" = no CORS headers)
	// Sample holds the default sampling settings of requests (nil =
	// model.DefaultSampleOpts), e.g. the recommendations of a model package.
	Sample *model.SampleOpts
}

// Server is an http.Handler generating text with one model.
type Server struct {
	m    *model.Model
	tok  *bpe.Tokenizer
	opts Options
	mux  *http.ServeMux
	// slot is held while generating: the model's activation buffers are
	// shared, and a single generation already uses all CPU threads.
	slot chan struct{}
}

// New creates a server. It takes over m, which must not be used elsewhere.
func New(m *model.Model, tok *bpe.Tokenizer, o Options) (*Server, error) {
	if o.MaxTokens <= 0 {
		o.MaxTokens = 1000
	}
	if v := o.Steer; v != nil && (len(v.Vec) != m.Cfg.Dim || v.Layer < 0 || v.Layer >= m.Cfg.Layers) {
		return nil, fmt.Errorf("server: steering vector (layer %d, dim %d) does not fit the model (%d layers, dim %d)",
			v.Layer, len(v.Vec), m.Cfg.Layers, m.Cfg.Dim)
	}
	s := &Server{m: m, tok: tok, opts: o, mux: http.NewServeMux(), slot: make(chan struct{}, 1)}
	s.mux.HandleFunc("GET /generate", s.handleGenerate)
	s.mux.HandleFunc("POST /generate", s.handleGenerate)
	s.mux.HandleFunc("GET /info", s.handleInfo)
	return s, nil
}

// ServeHTTP implements http.Handler.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if s.opts.CORS != "" {
		h := w.Header()
		h.Set("Access-Control-Allow-Origin", s.opts.CORS)
		if r.Method == http.MethodOptions {
			h.Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			h.Set("Access-Control-Allow-Headers", "Content-Type")
			w.WriteHeader(http.StatusNoContent)
			return
		}
	}
	s.mux.ServeHTTP(w, r)
}

// Request holds the parameters of /generate.
type Request struct {
	Prompt        string  `json:"prompt"`
	N             int     `json:"n"`
	Temperature   float32 `json:"temperature"`
	TopK          int     `json:"top_k"`
	TopP          float32 `json:"top_p"`
	RepeatPenalty float32 `json:"repeat_penalty"`
	NoRepeat      int     `json:"no_repeat"`
	Seed          uint64  `json:"seed"` // 0 = random
	Alpha         float32 `json:"alpha"`
}

func (s *Server) defaults() Request {
	so := model.DefaultSampleOpts()
	if s.opts.Sample != nil {
		so = *s.opts.Sample
	}
	return Request{N: min(defaultN, s.opts.MaxTokens), Temperature: so.Temperature, TopK: so.TopK,
		TopP: so.TopP, RepeatPenalty: so.RepeatPenalty, NoRepeat: so.NoRepeatNgram, Alpha: s.opts.Alpha}
}

func (s *Server) parse(w http.ResponseWriter, r *http.Request) (Request, error) {
	q := s.defaults()
	if r.Method == http.MethodPost {
		// Read everything: net/http notices a disconnected client only
		// after the body has been consumed.
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
		if err != nil {
			return q, err
		}
		dec := json.NewDecoder(strings.NewReader(string(body)))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&q); err != nil {
			return q, fmt.Errorf("bad JSON body: %w", err)
		}
		if _, err := dec.Token(); err != io.EOF {
			return q, fmt.Errorf("bad JSON body: unexpected data after the object")
		}
	} else {
		vals, err := url.ParseQuery(r.URL.RawQuery)
		if err != nil {
			return q, err
		}
		for k, v := range vals {
			if err := q.set(k, v[0]); err != nil {
				return q, err
			}
		}
	}
	return q, s.validate(q)
}

// set assigns a query parameter; names are the same as in the JSON body.
func (q *Request) set(name, val string) error {
	var err error
	float := func(p *float32) {
		var f float64
		f, err = strconv.ParseFloat(val, 32)
		*p = float32(f)
	}
	switch name {
	case "prompt":
		q.Prompt = val
	case "n":
		q.N, err = strconv.Atoi(val)
	case "temperature":
		float(&q.Temperature)
	case "top_k":
		q.TopK, err = strconv.Atoi(val)
	case "top_p":
		float(&q.TopP)
	case "repeat_penalty":
		float(&q.RepeatPenalty)
	case "no_repeat":
		q.NoRepeat, err = strconv.Atoi(val)
	case "seed":
		q.Seed, err = strconv.ParseUint(val, 10, 64)
	case "alpha":
		float(&q.Alpha)
	default:
		return fmt.Errorf("unknown parameter %q", name)
	}
	if err != nil {
		return fmt.Errorf("parameter %s: %w", name, err)
	}
	return nil
}

func (s *Server) validate(q Request) error {
	if q.N < 1 || q.N > s.opts.MaxTokens {
		return fmt.Errorf("n must be between 1 and %d", s.opts.MaxTokens)
	}
	if len(q.Prompt) > maxBody {
		return fmt.Errorf("prompt is longer than %d bytes", maxBody)
	}
	for _, f := range []float32{q.Temperature, q.TopP, q.RepeatPenalty, q.Alpha} {
		if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
			return fmt.Errorf("parameters must be finite numbers")
		}
	}
	return nil
}

// TokenEvent is the data of a "token" event.
type TokenEvent struct {
	Text string `json:"text"`
}

// DoneEvent is the data of the final "done" event.
type DoneEvent struct {
	Reason string `json:"reason"` // "stop" (the document ended) or "length"
	Tokens int    `json:"tokens"`
	Seed   uint64 `json:"seed"`
}

func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	q, err := s.parse(w, r)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	if q.Seed == 0 {
		q.Seed = 1 + rand.Uint64N(1<<53-1) // exactly representable in JavaScript
	}
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("X-Accel-Buffering", "no") // nginx: do not buffer the stream
	es := &eventStream{w: w, rc: http.NewResponseController(w)}
	defer es.rc.SetWriteDeadline(time.Time{}) // the connection may be reused
	// send the headers now, the request may have to wait for its turn
	if es.comment("ok") != nil {
		return
	}
	select {
	case s.slot <- struct{}{}:
		defer func() { <-s.slot }()
	case <-r.Context().Done():
		return
	}
	done, err := s.generate(r.Context(), q, func(text string) error {
		return es.event("token", TokenEvent{text})
	})
	if err == nil {
		es.event("done", done)
	}
}

// generate runs the model and passes the text to emit piece by piece. The
// caller must hold s.slot.
func (s *Server) generate(ctx context.Context, q Request, emit func(string) error) (DoneEvent, error) {
	s.m.Steer = nil
	if v := s.opts.Steer; v != nil {
		s.m.Steer = []model.SteerVec{{Layer: v.Layer, Vec: v.Vec, Alpha: q.Alpha}}
	}
	so := model.DefaultSampleOpts()
	so.Temperature, so.TopK, so.TopP = q.Temperature, q.TopK, q.TopP
	so.RepeatPenalty, so.NoRepeatNgram = q.RepeatPenalty, q.NoRepeat

	doc := s.tok.Special(bpe.DocToken)
	ids := append([]int32{doc}, s.tok.Encode(q.Prompt)...)
	rng := rand.New(rand.NewPCG(q.Seed, 7)) // same as tint gen
	res := DoneEvent{Reason: "length", Seed: q.Seed}
	var dec utf8Buffer
	err := ctx.Err()
	if err != nil {
		return res, err
	}
	s.m.Generate(ids, q.N, so, rng, doc, func(id int32, _ []float32) bool {
		if err = ctx.Err(); err != nil {
			return false
		}
		if id == doc {
			res.Reason = "stop"
			return false
		}
		res.Tokens++
		if text := dec.add(s.tok.TokenBytes(id)); text != "" {
			err = emit(text)
		}
		return err == nil
	})
	if err == nil {
		if text := dec.flush(); text != "" {
			err = emit(text)
		}
	}
	return res, err
}

func (s *Server) handleInfo(w http.ResponseWriter, r *http.Request) {
	info := map[string]any{
		"model":      s.opts.Name,
		"step":       s.opts.Step,
		"config":     s.m.Cfg,
		"defaults":   s.defaults(),
		"max_tokens": s.opts.MaxTokens,
		"steering":   s.opts.Steer != nil,
	}
	writeJSON(w, http.StatusOK, info)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// eventStream writes server-sent events, flushing each one.
type eventStream struct {
	w  io.Writer
	rc *http.ResponseController
}

func (e *eventStream) event(name string, data any) error {
	b, err := json.Marshal(data) // one line: JSON escapes newlines
	if err != nil {
		return err
	}
	return e.write(fmt.Sprintf("event: %s\ndata: %s\n\n", name, b))
}

func (e *eventStream) comment(s string) error { return e.write(": " + s + "\n\n") }

func (e *eventStream) write(s string) error {
	e.rc.SetWriteDeadline(time.Now().Add(writeTimeout))
	if _, err := io.WriteString(e.w, s); err != nil {
		return err
	}
	return e.rc.Flush()
}

// utf8Buffer turns token bytes into valid text. Tokens may end in the middle
// of a character; the incomplete bytes wait for the next token.
type utf8Buffer struct{ buf []byte }

func (u *utf8Buffer) add(b []byte) string {
	u.buf = append(u.buf, b...)
	end := len(u.buf)
	for i := end - 1; i >= 0 && i >= end-utf8.UTFMax; i-- {
		if utf8.RuneStart(u.buf[i]) {
			if !utf8.FullRune(u.buf[i:]) {
				end = i
			}
			break
		}
	}
	text := strings.ToValidUTF8(string(u.buf[:end]), "\uFFFD")
	u.buf = append(u.buf[:0], u.buf[end:]...)
	return text
}

func (u *utf8Buffer) flush() string {
	text := strings.ToValidUTF8(string(u.buf), "\uFFFD")
	u.buf = nil
	return text
}
