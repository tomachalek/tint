package server

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"tint/internal/bpe"
	"tint/internal/model"
	"tint/internal/steer"
)

func newTest(t *testing.T, o Options) (*Server, *httptest.Server) {
	t.Helper()
	c := bpe.Counter{}
	c.Add("příliš žluťoučký kůň úpěl ďábelské ódy, příliš žluťoučký kůň")
	tok := bpe.Train(c, 280, []string{bpe.DocToken}, 1, nil)
	m, err := model.New(model.Config{Vocab: tok.VocabSize(), Dim: 16, Layers: 2, Heads: 2, Ctx: 16, FFN: 32}, 1)
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(m, tok, o)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(s)
	t.Cleanup(ts.Close)
	return s, ts
}

// readStream collects the token texts and the done event (nil if missing).
func readStream(t *testing.T, resp *http.Response) (string, *DoneEvent) {
	t.Helper()
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); resp.StatusCode != 200 || ct != "text/event-stream" {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d, type %q: %s", resp.StatusCode, ct, b)
	}
	var text, event string
	var done *DoneEvent
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		if v, ok := strings.CutPrefix(sc.Text(), "event: "); ok {
			event = v
		}
		v, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		var err error
		if event == "token" {
			var e TokenEvent
			err = json.Unmarshal([]byte(v), &e)
			text += e.Text
		} else {
			done = &DoneEvent{}
			err = json.Unmarshal([]byte(v), done)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	return text, done
}

func post(t *testing.T, ts *httptest.Server, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(ts.URL+"/generate", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

// The untrained model produces invalid byte runs; Decode collapses a run
// into one replacement character, the stream may not.
var badRun = regexp.MustCompile("\uFFFD+")

func TestGenerate(t *testing.T) {
	s, ts := newTest(t, Options{})
	const prompt = "příliš žluťoučký"
	ids := append([]int32{s.tok.Special(bpe.DocToken)}, s.tok.Encode(prompt)...)
	n := len(ids)
	out := s.m.Generate(ids, 40, model.DefaultSampleOpts(), rand.New(rand.NewPCG(5, 7)), ids[0], nil)
	gen, reason := out[n:], "length"
	if gen[len(gen)-1] == ids[0] {
		gen, reason = gen[:len(gen)-1], "stop"
	}
	want := badRun.ReplaceAllString(s.tok.Decode(gen), "\uFFFD")

	text, done := readStream(t, post(t, ts, `{"prompt":"`+prompt+`","n":40,"seed":5}`))
	if got := badRun.ReplaceAllString(text, "\uFFFD"); got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if done == nil || *done != (DoneEvent{reason, len(gen), 5}) {
		t.Errorf("done = %+v, want %s %d", done, reason, len(gen))
	}
	resp, err := http.Get(ts.URL + "/generate?n=40&seed=5&prompt=" + url.QueryEscape(prompt))
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := readStream(t, resp); got != text {
		t.Errorf("GET %q differs from POST %q", got, text)
	}
}

func TestSteer(t *testing.T) {
	v := &steer.Vector{Layer: 1, Vec: make([]float32, 16)}
	for i := range v.Vec {
		v.Vec[i] = float32(i%3) - 1
	}
	_, ts := newTest(t, Options{Steer: v, Alpha: 50})
	steered, _ := readStream(t, post(t, ts, `{"seed":5}`))
	plain, _ := readStream(t, post(t, ts, `{"seed":5,"alpha":0}`))
	if steered == plain {
		t.Error("steering has no effect")
	}
	s, _ := newTest(t, Options{})
	if _, err := New(s.m, s.tok, Options{Steer: &steer.Vector{Layer: 1, Vec: v.Vec[:8]}}); err == nil {
		t.Error("vector of a wrong size accepted")
	}
}

func TestBadRequests(t *testing.T) {
	_, ts := newTest(t, Options{MaxTokens: 50})
	check := func(resp *http.Response, what string) {
		defer resp.Body.Close()
		var e map[string]string
		json.NewDecoder(resp.Body).Decode(&e)
		if resp.StatusCode != 400 || e["error"] == "" {
			t.Errorf("%.40s: status %d, %v", what, resp.StatusCode, e)
		}
	}
	for _, b := range []string{``, `{`, `{} {}`, `{"n":0}`, `{"n":51}`, `{"tempreature":1}`, `{"n":"x"}`,
		`{"prompt":"` + strings.Repeat("a", maxBody) + `"}`} {
		check(post(t, ts, b), b)
	}
	for _, q := range []string{"n=x", "temperature=NaN", "alpha=Inf", "foo=1", "seed=-1", "prompt=%zz"} {
		resp, err := http.Get(ts.URL + "/generate?" + q)
		if err != nil {
			t.Fatal(err)
		}
		check(resp, q)
	}
}

func TestCORS(t *testing.T) {
	for _, origin := range []string{"*", ""} {
		_, ts := newTest(t, Options{CORS: origin})
		req, _ := http.NewRequest(http.MethodOptions, ts.URL+"/generate", nil)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if got := resp.Header.Get("Access-Control-Allow-Origin"); got != origin {
			t.Errorf("origin %q, want %q", got, origin)
		}
		if ok := resp.StatusCode == http.StatusNoContent; ok != (origin != "") {
			t.Errorf("cors %q: preflight status %d", origin, resp.StatusCode)
		}
	}
}

func TestInfo(t *testing.T) {
	_, ts := newTest(t, Options{Name: "x.ckpt"})
	resp, err := http.Get(ts.URL + "/info")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var info struct {
		Model    string
		Defaults Request
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil || info.Model != "x.ckpt" || info.Defaults.N != defaultN {
		t.Errorf("info = %+v, %v", info, err)
	}
}

func TestParallel(t *testing.T) {
	_, ts := newTest(t, Options{})
	want, _ := readStream(t, post(t, ts, `{"seed":9}`))
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			resp, err := http.Get(ts.URL + "/generate?seed=9")
			if err != nil {
				t.Error(err)
				return
			}
			defer resp.Body.Close()
			b, err := io.ReadAll(resp.Body)
			if err != nil || !strings.Contains(string(b), "event: done") {
				t.Errorf("incomplete stream: %v", err)
			}
		})
	}
	wg.Wait()
	if got, _ := readStream(t, post(t, ts, `{"seed":9}`)); got != want {
		t.Error("result changed after parallel requests")
	}
}

// A client that goes away must stop its generation, or its waiting.
func TestDisconnect(t *testing.T) {
	const huge = 1 << 30
	s, ts := newTest(t, Options{MaxTokens: huge})
	// without the end-of-document token the generation would never finish
	doc := s.tok.Special(bpe.DocToken)
	c := s.m.Cfg.Dim
	for i := range c {
		s.m.P.WTE.Data[int(doc)*c+i] = 0
	}
	open := func() (*http.Response, context.CancelFunc) {
		ctx, cancel := context.WithCancel(context.Background())
		req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/generate", strings.NewReader(`{"n":1073741824,"top_k":1,"temperature":0}`))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp, cancel
	}
	first, cancel1 := open()
	defer first.Body.Close()
	br := bufio.NewReader(first.Body)
	for { // wait until it generates
		l, err := br.ReadString('\n')
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasPrefix(l, "event: token") {
			break
		}
	}
	waiting, cancel2 := open()
	defer waiting.Body.Close()
	cancel2()
	cancel1()
	select {
	case s.slot <- struct{}{}:
		<-s.slot
	case <-time.After(5 * time.Second):
		t.Fatal("generation still running after the client disconnected")
	}
}

func TestUTF8Buffer(t *testing.T) {
	var u utf8Buffer
	var got []string
	for _, b := range []string{"k\xc5", "\xaf", "\xc5\x88 \xe2\x82", "\xac", "\xff", "a\xc5"} {
		got = append(got, u.add([]byte(b)))
	}
	got = append(got, u.flush())
	want := []string{"k", "ů", "ň ", "€", "\uFFFD", "a", "\uFFFD"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("got %q, want %q", got, want)
	}
}
