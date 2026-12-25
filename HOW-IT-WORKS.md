# How tint works, step by step

An explanation for readers who know neural networks and backpropagation, and
have heard of attention, but haven't looked inside a language model. The
numbers come from a run of the "small" model on a general Czech corpus of about
120M positions.

## 1. From corpus to numbers (`tint prep`)

**Reading the vertical file.** Manatee vertical files have one word per line,
with extra columns (lemma, tag), plus structure tags such as
`<doc genre="news">` and `<p>`. The parser rebuilds normal running text
from them:

- it joins words with spaces;
- `<g/>` means "no space here", for example before a comma;
- the end of a paragraph becomes a newline.

It also remembers each document's attributes, which later lets us pick out
only the news documents.

**Tokenization (BPE).** The network can't read text, only integers from a
fixed vocabulary. There are three options:

- **Whole words:** Czech inflection makes the vocabulary enormous.
- **Single characters:** sequences get very long and the model wastes
  capacity on spelling.
- **BPE (Byte Pair Encoding):** the compromise we use. It starts with single
  bytes and repeatedly merges the most frequent adjacent pair into a new
  symbol. For example, `p`+`o` becomes `po`, then `po`+`li` becomes `poli`,
  and so on. It stops at **4096 symbols**.

Common words end up as one token. Rare words split into pieces, for example
` silnic` + `ích`. On that corpus, a word averages about 1.85 tokens.

**Output files.**

- `train.bin` / `val.bin`: the whole corpus as one long array of 16-bit token
  IDs, 223M tokens in total. About 1% is held back as validation data that the
  model never trains on. We use it to check whether the model generalizes or
  just memorizes.
- A document index that maps token ranges to document attributes, used later
  for filtering.

## 2. The model (a small GPT)

Its whole job is this: **given the previous tokens, output a probability
distribution over the next token.** Everything else follows from that.

The "small" preset has about 4.2M parameters: d=256, 4 layers, 4 heads,
context of 128 tokens.

**a) Embedding.** Each token ID looks up a learned vector of 256 numbers. A
second learned vector is added for the token's *position* (0…127), so the
model knows word order. The result is a 128×256 matrix, one row per token.
This row is called the **residual stream**. The best way to picture it is as
each token's "working memory", which every layer reads from and writes back
to.

**b) Four identical transformer blocks.** Each block does two things, and each
*adds* its result to the residual stream rather than replacing it:

1. **Attention: tokens exchange information.** Each token computes three
   vectors from its current state:
   - a **query** ("what am I looking for?");
   - a **key** ("what do I contain?");
   - a **value** ("what do I pass on if chosen").

   The dot product query·key between token *i* and every earlier token *j*
   gives a score. A softmax turns the scores into weights that sum to 1.
   Token *i* then receives the weighted average of the values.
   - **Causal mask:** a token may only look backwards. Otherwise predicting
     the next word would be cheating.
   - **Heads:** there are 4 heads, each with its own query/key/value
     projections on a 64-dimensional slice. Different heads learn different
     jobs. One might find the previous token, another the subject of the
     sentence, another the opening quote mark.
   - The GUI's attention heatmap is exactly these softmax weights. The panel
     below it shows the whole calculation for one token and head: query·key,
     the scaled score, the softmax weight, and how much of each value is
     passed on.
2. **MLP: each token "thinks" on its own.** This is a classic two-layer
   network applied to every position separately: 256 → 1024 → 256, with a
   GELU nonlinearity. It is where most of the "knowledge" is stored: word-form
   patterns, collocations, and so on. The neuron view in the GUI shows these
   1024 activations.

Before each sub-part there is a **LayerNorm**, which rescales the vector to
keep the numbers in a healthy range. The "add, don't replace" structure
(residual connections) is what lets gradients flow through deep stacks.

**c) Output.** The final residual vector is multiplied by the *same* embedding
matrix, transposed. This is called weight tying and saves about 1M
parameters. The result is 4096 scores ("logits"), one per vocabulary token,
and a softmax turns them into probabilities.

**Logit lens (GUI).** You can apply that output step to the residual stream
*after any layer*. This shows what the model "would guess" at that point, so
you can watch the guess sharpen layer by layer.

## 3. Training (`tint train`)

This is ordinary supervised learning, exactly as you know it:

- Take a batch of 32 random 128-token windows from `train.bin`.
- At **every** position, the target is simply the next token in the text. One
  window therefore gives 128 training examples, and no labeling is needed.
- The loss is **cross-entropy**: −log(probability the model gave to the
  correct next token), averaged.
- Backpropagation computes the gradients. The backward pass for every layer
  is written by hand and checked against numerical finite differences in the
  tests.
- **AdamW** updates the weights. It is SGD with per-parameter adaptive step
  sizes and momentum, plus weight decay, which pulls weights slightly toward
  zero as regularization.
- **Learning-rate schedule:** short warm-up, then cosine decay to a small
  value. The `lr` column in the log shows it falling.
- **Gradient clipping:** if the gradient norm (`|g|` in the log) is too
  large, it is scaled down to avoid sudden blow-ups.

**How to read the loss numbers:**

- **8.3 = ln(4096):** a random model, where every token is equally likely.
- **3.66 (our final val loss):** e^3.66 ≈ 39. On average the model is about
  as uncertain as choosing among 39 equally likely tokens. That sounds bad,
  but many continuations really are valid, and good grammar already fits in
  that range. Big models reach about 2 on similar text.
- **Train vs. val:** train loss is noisy because it comes from one batch. Val
  loss is the honest number. They stayed close together, so the model is not
  overfitting. With 4M parameters and 223M tokens, it is far too small to
  memorize.

**Speed (SIMD).** Almost all the compute is matrix multiplication. tint has a
hand-tuned AVX2/FMA kernel, generated as Go assembly with the `avo` tool:

- It computes a 6×16 block of the output in CPU registers, 8 floats per
  instruction, using fused multiply-add.
- Matrices are "packed" into cache-friendly tiles first.
- Tiles are spread across threads.

This is about 10× faster than plain Go loops.

**What the network learns over time:** first word frequencies, then spelling
of word pieces, then agreement and endings, then punctuation and dialogue
structure. Higher-level meaning (staying on topic, facts) needs far bigger
models. That is why the output is grammatical but drifts.

## 4. Generation (`tint gen`)

Generation runs the model on the prompt, takes the next-token distribution,
**samples** one token, appends it, and repeats.

- **Temperature (0.8):** divides the logits before the softmax. Below 1 makes
  the model more conservative; above 1 makes it wilder.
- **Top-k (40):** only the 40 most likely tokens are allowed, which cuts off
  the long tail of nonsense.
- **Repetition penalty:** slightly lowers tokens that already appeared,
  because small models love loops.

Always picking the single most likely token instead (greedy decoding)
produces dull, repetitive text.

## 5. Steering vectors (`tint steer`), with no training

**Idea:** concepts are roughly *directions* in the residual stream.

1. Run the model on many passages of set A (news) and set B (fiction).
2. At layer 2, average the residual vectors for each set.
3. v = mean(A) − mean(B) is the "news minus fiction" direction.
4. During generation, add α·v to every token's residual stream at that layer.

This shifts the model's internal state toward "I'm reading a newspaper", and
everything after that layer follows.

- **α too small:** no visible effect.
- **α too large:** you push the activations into a region the model never
  saw, and you get garbage such as the number soup at α=8.

**Why news vs. fiction worked but cars didn't:** news vs. fiction is a huge,
consistent difference that affects every token. The car vector was "passages
containing car words" minus "random passages". But most passages containing
*silnice* or *auto* are themselves from novels, so the difference mostly
captured "fiction style" instead of "cars". The method is only as good as the
contrast between your two sets.

## 6. Reinforcement learning (`tint rl`)

Here there is no "correct next token". There is only a **score for a whole
generated text**. The steps:

1. Generate 16 continuations (rollouts) from prompts.
2. Score each one with the **reward**: the number of distinct lexicon words it
   contains (auto, řidič, …).
3. **REINFORCE:** for each rollout, compute the gradient of log-probability of
   the tokens it generated. Multiply that by the **advantage**: the rollout's
   reward minus the group average, normalized. Above-average samples have
   their tokens made more likely; below-average samples less likely. It's like
   training on your own outputs, weighted by how good they were.
4. **KL penalty (β):** a frozen copy of the original model is kept. Rollouts
   that drift far from what the original model would say are penalized. The
   KL in the log measures how far the policy has moved. This is the leash that
   keeps the language fluent.

This is the same principle as RLHF in ChatGPT-style models. There, the reward
comes from a learned "human preference" model instead of a word list. In the
GUI you can be the reward yourself with 👍/👎.

**What we observed (textbook RL failures):**

- **Sparse reward:** the model almost never writes car words by chance. All 16
  samples score 0, all advantages are 0, the gradient is 0, and nothing is
  learned. Fixing this needed prompts and a higher learning rate.
- **Reward hacking:** with a weak leash (β=0.05), once it discovered car
  words, it optimized *exactly what we asked for*: as many car words as
  possible, grammar be damned. That gives "dálnice, silnice, řidiči…". The KL
  shot up to ~70, which is the warning sign.
- **Leash too tight (β=0.4):** the penalty dominated and it never found the
  reward. The model just drifted randomly a bit.

The sweet spot lies in between. That's why saving checkpoints along the way
would help: the good model probably existed somewhere around steps 100–120 of
the first run.

## 7. Subcorpus fine-tuning (third steering method)

This is the plainest method: continue normal training, but only on documents
matching a filter, for example `genre=news`. The model then shifts its
style toward that data. It's reliable, but you need suitable data, while RL
only needs a scoring function.

## How it maps to the GUI

| Tab | What you see |
|---|---|
| Predictions | The next-token probabilities (sections 2c and 4). Token colours show surprisal, i.e. how unexpected each actual token was. |
| Attention | The softmax weights per layer and head (section 2b). The query/key/value table shows where the weights come from. Head ablation lets you switch a head off and watch predictions change. |
| Neurons | Residual stream and MLP activations, plus the logit lens per layer. |
| Training | Live loss curves (section 3). |
| Steering | Steering vectors with an α slider (section 5), RL with reward/KL curves and 👍/👎 (section 6). |

**Suggestions to play with:**

- In the Attention tab, find the head that links a closing `“` back to the
  opening `„`.
- Slide α on the news vector and watch where in the text it "flips".
