# tint — a tiny transformer playground in Go

`tint` trains a small GPT-style language model (≈0.7–10 M parameters) on the CPU,
using corpora in the Manatee **vertical** format. It continues text you give it and
ships with a [Gio](https://gioui.org) GUI. The GUI shows how the network works:
next-token predictions, attention patterns, MLP neurons, the residual stream and the
logit lens. You can also *steer* the model towards a topic or mood and watch the
effect in its output.

Everything is plain Go. Matrix multiplication uses hand-written AVX2/FMA assembly
kernels (generated with [avo](https://github.com/mmcloughlin/avo)), with a
pure-Go fallback on other CPUs.

New to transformers? [HOW-IT-WORKS.md](HOW-IT-WORKS.md) walks through every step,
from the vertical file to RL steering.

## Quick start (synthetic demo corpus, ~1 minute)

```sh
make                    # = go build -o tint ./cmd/tint; "make help" lists other targets

./tint demo-corpus -o demo.vert                  # 6000 docs in 3 genres: auto / smutek / priroda
./tint prep -o demodata -vocab 1024 demo.vert    # tokenizer + token shards
./tint train -data demodata -o demo.ckpt -preset tiny -steps 600
./tint gen -m demo.ckpt "Starý pán"
./tint gui -m demo.ckpt -prompt "Starý pán koupil"
```

## A real corpus

```sh
./tint prep -o data corpus.vert.gz                 # columns: word, lemma, ... (see -h)
./tint train -data data -o model.ckpt            # "small": 4.2M params, ctx 128
./tint gui -m model.ckpt
```

* `prep` reads `<doc …>` attributes, uses `</p>` as a newline and `<g/>` (glue) to
  rebuild the spacing. It trains a byte-level BPE tokenizer (`-vocab 4096`) and writes
  `train.bin` / `val.bin`. It also writes `docs.jsonl` (document attributes, for
  subcorpus selection) and `forms.tsv` (lemma → word forms, used to expand lexicons).
  Useful flags are `-word-col`, `-lemma-col`, `-doc`, `-par` and `-max` (limit the
  number of corpus positions).
* `train` resumes automatically from `-o` if the checkpoint exists. Ctrl-C saves
  and stops. Expect about 11k tokens/s for `small` on a 24-core AVX2 machine. A run
  of 20k steps × 16 × 128 tokens takes roughly an hour. Readable Czech appears at
  a validation loss of about 3.5 or lower.
* Presets:

  | Preset | dim | layers | heads | ctx | Params (4k vocab) |
  |--------|-----|--------|-------|-----|-------------------|
  | `tiny`  | 128 | 3 | 4 | 64  | ~1.1 M |
  | `small` | 256 | 4 | 4 | 128 | ~4.2 M |
  | `base`  | 384 | 6 | 6 | 128 | ~12.3 M |
  | `medium` | 512 | 8 | 8 | 256 | ~27 M (GPU) |
  | `large`  | 640 | 10 | 10 | 256 | ~52 M (GPU) |

* You can also start the GUI with only `-data dir`. It then shows an untrained model,
  and you can train it from the **Training** tab while the visualisations update
  live.

## Training on an NVIDIA GPU

```sh
make cuda                                        # needs the CUDA toolkit (12.8+ for RTX 50xx)
./tint train -gpu -data data -o model.ckpt -batch 32
```

* The GPU path runs everything on the GPU: matrix products via cuBLAS, every other
  operation via the kernels in `internal/gpu/kernels.cu`. Weights, gradients,
  optimizer state and activations stay in GPU memory; each step uploads only the
  token ids and downloads only the losses.
* TF32 tensor cores are used by default. Use `-fp32` for exact float32 math, about
  2.5× slower.
* On an RTX 5060 Ti at batch 32, a training step runs at ~310k tokens/s for `small`
  and ~148k tokens/s for `base`, about 34× faster than 12 CPU cores.
* Checkpoints are the same as on the CPU, so a run can switch between CPU and GPU at
  any checkpoint. Generation, steering, RL and the GUI still run on the CPU.
* The CUDA path is set in the `Makefile` (`CUDA`, `CUDA_ARCH`). `make test-cuda`
  checks every GPU kernel, the forward and backward passes and AdamW against the CPU
  implementation. Use the same variables for `make test-cuda` as for `make cuda`.
* On another machine, override the variables. For example, on a headless server with
  an H100 and a gcc that is too new for nvcc:

  ```sh
  make cuda CUDA=/usr/local/cuda CUDA_ARCH=sm_90 NVCCFLAGS="-ccbin g++-14" TAGS=nogui
  ```

  `TAGS=nogui` leaves out the GUI, so the X11/Wayland development libraries are not
  needed.

* Big corpora in one command: `cd runs && nohup ./big-train.sh NAME corpus.vert &`
  prepares the data, works out the steps for `EPOCHS` passes and trains `PRESET`
  (default `large`) on the GPU. The comments at the top of the script describe
  the settings.
* Poetry: `tint prep -par l -stanza lg …` ends each verse with a newline and each
  stanza with an empty line (use the corpus's structure names). Empty tags count
  too: corpora whose verses end with `<lb/>`, stanzas are `<p>`) need
  `-par lb,line -stanza p`. A "stanza" with fewer than `-stanza-min-lines` (2)
  lines only ends the line, so titles and one-`<p>`-per-verse texts don't turn into
  one-line stanzas.

## Mixing in a topic: tint-select (the Electronic Bard recipe)

`tint-select` (a separate binary, built by `make build` / `make cuda`) scores
parts of a vertical by the density of dictionary words and writes the densest
ones as a new vertical. `-versify` cuts that prose into short lines (`<l>`) and
stanzas (`<lg>`), so it can be mixed into a poetry corpus without teaching the
model that technical words mean prose:

```sh
# how much is there? (if whole books are single documents, score paragraphs)
./tint-select -lex-file runs/cyber.txt -lemma-col 2 -tag-col 4 -unit p -min-distinct 2 -dry general.vert
# write ~4M positions of computer/cybernetics text as verse (about 3 min for 120M positions)
./tint-select -lex-file runs/cyber.txt -lemma-col 2 -tag-col 4 -unit p -min-distinct 2 \
    -min-density 20 -versify -o runs/cyber-verse.vert general.vert
# poetry + about 5–10 % of the versified tech text, one tokenizer for all
./tint prep -par l -stanza lg -o bard poetry1.vert poetry2.vert runs/cyber-verse.vert
```

`-budget N` takes the densest units up to N positions. `-tag-col` lets the
versifier cut lines before conjunctions and prepositions. Selected paragraphs
next to each other stay in one document. After training, push the Bard with prompts
("Ó kybernetiko,"), a steering vector, and RL:
`./tint rl -gpu -lex-file cyber.txt -lex-cap 3 -rhyme 2 -form 1 -len 64 -beta 0.2 -save-every 25 …`.

Small models like to loop ("ó stroji, ó stroji, ó stroji…"). `tint gen -no-repeat 4`
(the "no-repeat n-gram" slider in the GUI) never repeats a sequence of 4 tokens.
3 gets choppy, and 5 still lets short loops through. It is off by default because it
also blocks refrains, and because it hides what the model itself would do.
RL rollouts never use it: their gradient needs the model's real probabilities.

## Model packages (.tint)

A checkpoint needs its prepared data directory, because the tokenizer lives
there. `tint pack` puts everything needed to *run* a model into one file:
weights (without the optimizer state, so about a third of a training
checkpoint), tokenizer, word forms (for RL dictionaries), steering vectors,
recommended generation settings and example prompts:

```sh
./tint pack -m runs/model-rl.ckpt -o bard.tint -name "Electronic Bard" -no-repeat 4 \
    -steer 'cyber=steer-cyber.json:0.5:more technical vocabulary' \
    -prompt 'Elektronka v noci\nmá tisíce moci,\n'
./tint info bard.tint                    # manifest + checksum verification
./tint gen -m bard.tint                  # the package's prompts and settings
./tint gen -m bard.tint -steer cyber     # a packaged vector, at its recommended alpha
./tint gui -m bard.tint                  # vectors preloaded (off), settings applied
```

Every command's `-m` accepts a checkpoint or a package. Flags you give always
win over the package's recommendations (`-no-repeat 0`, `-alpha 1`). `-steer`
takes a file path or the name of a vector in the package. A package is a plain
tar file (`tar tvf bard.tint`); the manifest comes first, and the weights are
stored uncompressed.

Packages are never modified. To change one, derive a new one with
`tint pack -m bard.tint -o bard2.tint …`, which copies everything and
applies the flags (`-drop-steer`, `-clear-defaults`, new `-prompt`s, …).
`tint rl -m bard.tint -o bard-rl.tint` also writes a derived package. The
tokenizer can't be replaced: the weights only make sense with the token ids
they were trained on.

Work that needs the training texts still needs the data directory:
computing steering vectors, RL with prompts taken from the corpus, and
training. Fine-tuning can start from a package
(`tint train -init bard.tint -data DIR`). With `-data`, the data must have
been prepared with the same tokenizer.

## Steering

There are three ways, from cheapest to most involved:

1. **Activation steering** (no training). This uses the difference between the mean
   residual-stream activations on two sets of texts, added with strength α during
   generation.
   ```sh
   ./tint steer -m model.ckpt -a filter:genre=auto -b random -o cars.json
   ./tint steer -m model.ckpt -a words:smutný,plakat,slza -o sad.json   # around lemma occurrences
   ./tint gen -m model.ckpt -steer cars.json -alpha 4 "Včera večer"
   ```
   In the GUI (Steering tab) you can compute vectors and move the α sliders. The
   Predictions tab then shows the next-token distribution shifting.
2. **Reinforcement learning (REINFORCE + KL penalty).** The model samples
   continuations, and a reward scores them. Continuations above the batch average
   are made more likely. The KL term (β) against the frozen original keeps the text
   fluent.
   ```sh
   ./tint rl -m model.ckpt -o model-cars.ckpt -lex "auto 1, motor 1, řidič 1, silnice 1"
   ```
   Lemmas are expanded to all of their word forms; `kyberneti*` matches by prefix,
   and `-lex-file` takes one `word [weight]` per line (`#` starts a comment). The
   reward can also score the *shape* of the text:
   `-rhyme 2` scores end rhymes (AABB/ABAB) and `-form 1` scores short verse lines
   with no prose. Cap the lexicon part with `-lex-cap 3`, otherwise piling up word
   forms beats everything else. With several parts, the log shows each mean.
   `-save-every 25` keeps intermediate checkpoints, so you can pick the last one
   that is still fluent. In the GUI you can also be the
   reward model yourself ("Human feedback": mark samples Good/Bad, then press
   *Update*), which is a miniature RLHF.
3. **Subcorpus fine-tuning**:
   `./tint train -data data -init model.ckpt -o model-sad.ckpt -filter genre=smutek -steps 2000 -lr 3e-4`

## GUI tour

`./tint gui` without `-m` starts with only the **Model** tab, where you can choose a
package. The other tabs appear once a model is loaded.

* **Model**: file selector for `.tint` packages, and information about the loaded model.
  You can load a different model at any time (stop training or RL first). A text you
  have written stays, so you can compare models on it.
* **Predictions**: tokens coloured by surprise. Click one to see the next-token
  distribution, and the logit lens (what the residual stream would predict after
  each layer).
* **Attention**: the T×T pattern of any head, plus all heads at a glance. Tokens are
  coloured by how much the selected token attends to them. You can disable heads
  (ablation) and see the effect. The query/key/value panel below works through the
  calculation for the selected token and head with the model's real numbers.
* **Neurons**: MLP activations of every layer for the selected token. Click a neuron
  to colour the text by its activation. There is also a residual-stream bar chart.
* **Training**: start, pause and save; loss/validation curves, throughput and samples.
* **Steering**: steering vectors with α sliders, and RL with a lexicon or human
  reward. Charts show reward and KL.

`./tint gui -m model.ckpt -snapshot shots/` renders every tab offscreen to PNG files,
with no display needed.

## HTTP server

`tint server` lets a web page generate text and receive the tokens as they come, as
server-sent events (SSE):

```sh
./tint server -m model.ckpt                      # http://127.0.0.1:8080, see -h
curl -N localhost:8080/generate --json '{"prompt": "Starý pán", "n": 50}'
```

```
event: token
data: {"text":" koupil"}

event: done
data: {"reason":"length","tokens":50,"seed":123}
```

The prompt is not repeated in the output. `reason` is `stop` when the model ended the
document, otherwise `length`. In a browser:

```js
const params = new URLSearchParams({prompt: "Starý pán", n: 50, no_repeat: 4});
const es = new EventSource("http://localhost:8080/generate?" + params);
es.addEventListener("token", e => { output.textContent += JSON.parse(e.data).text; });
es.addEventListener("done", () => es.close());   // required, see below
es.onerror = () => es.close();
```

`EventSource` reconnects whenever a stream ends, which would generate the text again,
so always close it on `done` and on errors. With `fetch`, which can POST and be aborted:

```js
const resp = await fetch("http://localhost:8080/generate", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({prompt: "Starý pán", n: 50}),
});
if (!resp.ok) throw new Error((await resp.json()).error);
const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
for (let buf = "";;) {
  const {done, value} = await reader.read();
  if (done) break;
  buf += value;
  const events = buf.split("\n\n");
  buf = events.pop();                            // may be incomplete
  for (const ev of events) {
    const [, type, data] = ev.match(/^event: (.*)\ndata: (.*)$/) ?? [];
    if (type === "token") output.textContent += JSON.parse(data).text;
  }
}
```

* Parameters of `/generate` (all optional, the same for GET and POST): `prompt`, `n`
  (100), `temperature` (0.8), `top_k` (40), `top_p` (0 = off), `repeat_penalty` (1.1),
  `no_repeat` (0 = off), `seed` (0 = random) and `alpha` (steering strength, with
  `-steer file.json`). Invalid ones return status 400 and `{"error": "…"}`.
* `GET /info` describes the model and the defaults.
* One text is generated at a time, on the CPU; other requests wait for their turn.
  Closing the connection stops the generation.
* Only this computer can connect by default. `-addr :8080` opens the server to the
  network, but it has no authentication. Pages of any origin may call it; restrict
  that with `-cors https://my.page`.

## Layout

```
cmd/tint/            CLI (prep, train, gen, steer, rl, gui, server, info, demo-corpus)
cmd/tint-select/     topic subcorpus extraction + versification (separate binary)
internal/corpsel/    unit scoring, selection, versifier
internal/kern/       SGEMM (packed, blocked, multi-threaded) + AVX2/FMA micro-kernel, dot, axpy
internal/kern/asmgen avo generator for kern_amd64.s (go generate ./internal/kern)
internal/gpu/        CUDA device, cuBLAS GEMM, kernels.cu (build tag "cuda")
internal/gpumodel/   the GPT on the GPU: forward, backward, AdamW
internal/model/      GPT: hand-written forward/backward, AdamW, sampling, checkpoints
internal/modelpkg/   single-file model packages (.tint): write, read, verify, derive
internal/vert/       vertical file parser
internal/bpe/        byte-level BPE tokenizer
internal/data/       prep pipeline, token shards, doc index, attribute filters
internal/train/      training loop (CPU or GPU backend)
internal/steer/      steering vectors, RL, rewards (lexicon, rhyme, verse form)
internal/gui/        Gio application
internal/server/     HTTP server, token streaming (SSE)
```

## Tests

```sh
go test ./...                                  # kernels vs reference, gradient checks, overfit, pipeline
go test -bench . ./internal/kern               # GFLOPS, SIMD vs generic
go test -bench TrainStepSmall ./internal/model # training throughput
make test-cuda bench-cuda                      # GPU vs CPU: correctness and speed
```

A few GPU tests compare CPU and GPU on a real trained model. They use
`$TINT_TEST_CKPT`, or else `runs/test-small.ckpt` (e.g. a symlink to any "small"
checkpoint), and are skipped when there is none.
