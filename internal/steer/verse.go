package steer

import (
	"strings"
	"unicode"
)

// Verse rewards for RL: they score the shape of a generated text, not its
// vocabulary, so they can be combined with a lexicon reward ("poems about
// machines") without the lexicon alone pulling the model into word salad.
//
// Only complete lines count (those followed by a newline): the last,
// unfinished line of a rollout is ignored.

// completeLines returns the non-empty complete lines of text.
func completeLines(text string) []string {
	i := strings.LastIndexByte(text, '\n')
	if i < 0 {
		return nil
	}
	var out []string
	for _, l := range strings.Split(text[:i], "\n") {
		if l = strings.TrimSpace(l); l != "" {
			out = append(out, l)
		}
	}
	return out
}

func lineWords(l string) []string {
	return strings.FieldsFunc(l, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
}

// FormOptions sets the line length (in words) that counts as verse.
type FormOptions struct {
	MinWords, MaxWords int
}

// VerseForm scores how much text looks like verse, from about -1 (long
// prose lines) to 1 (several lines of MinWords..MaxWords words):
// the mean line score times min(1, lines/3), so a single line is not enough.
// A line scores 1 inside the range, 0.3 within 2 words of it, -1 when
// longer than twice MaxWords and 0 otherwise. Repeated lines score -1.
func VerseForm(text string, o FormOptions) float32 {
	if o.MinWords <= 0 {
		o.MinWords = 3
	}
	if o.MaxWords < o.MinWords {
		o.MaxWords = max(9, o.MinWords)
	}
	lines := completeLines(text)
	if len(lines) == 0 {
		// no line break at all: prose, unless it is still short
		if len(lineWords(text)) > 2*o.MaxWords {
			return -1
		}
		return 0
	}
	seen := map[string]bool{}
	var s float32
	for _, l := range lines {
		n := len(lineWords(l))
		key := strings.ToLower(l)
		switch {
		case seen[key]:
			s -= 1
		case n >= o.MinWords && n <= o.MaxWords:
			s += 1
		case n >= o.MinWords-2 && n <= o.MaxWords+2:
			s += 0.3
		case n > 2*o.MaxWords:
			s -= 1
		}
		seen[key] = true
	}
	return s / float32(len(lines)) * min(1, float32(len(lines))/3)
}

// Rhyme scores end rhymes: the fraction of complete lines (from the second
// on) whose last word rhymes with the last word of one of the two previous
// lines (AABB or ABAB). A rhyme over the last two syllables (noci / moci)
// or of two one-syllable words (stroj / boj) counts 1; matching only the
// last vowel and what follows (stroje / kole) counts 0.5. The same word
// twice does not rhyme.
func Rhyme(text string) float32 {
	lines := completeLines(text)
	if len(lines) < 2 {
		return 0
	}
	ends := make([]string, len(lines))
	for i, l := range lines {
		if w := lineWords(l); len(w) > 0 {
			ends[i] = strings.ToLower(w[len(w)-1])
		}
	}
	var s float32
	for i := 1; i < len(ends); i++ {
		best := float32(0)
		for j := max(0, i-2); j < i; j++ {
			best = max(best, RhymeScore(ends[j], ends[i]))
		}
		s += best
	}
	return s / float32(len(ends)-1)
}

// RhymeScore compares two words: 1 for a full rhyme, 0.5 for a weak one
// (see Rhyme), 0 otherwise.
func RhymeScore(a, b string) float32 {
	a, b = sound(a), sound(b)
	if a == "" || b == "" || a == b {
		return 0
	}
	a1, a2, an := rhymeKeys(a)
	b1, b2, bn := rhymeKeys(b)
	switch {
	case a1 == "" || a1 != b1:
		return 0
	case an >= 2 && bn >= 2 && a2 == b2:
		return 1
	case an == 1 && bn == 1:
		return 1
	}
	return 0.5
}

// sound approximates the pronunciation of a Czech word for rhyming:
// y/ý sound like i/í, ů like ú, ě like e (after a softened consonant), and
// a final voiced consonant is devoiced.
func sound(w string) string {
	w = strings.ToLower(w)
	w = strings.NewReplacer("y", "i", "ý", "í", "ů", "ú", "ě", "e", "ch", "x").Replace(w)
	r := []rune(w)
	if len(r) == 0 || !unicode.IsLetter(r[len(r)-1]) {
		return ""
	}
	devoice := map[rune]rune{'b': 'p', 'd': 't', 'ď': 'ť', 'g': 'k', 'h': 'x', 'v': 'f', 'z': 's', 'ž': 'š'}
	if d, ok := devoice[r[len(r)-1]]; ok {
		r[len(r)-1] = d
	}
	return string(r)
}

func isVowel(r rune) bool { return strings.ContainsRune("aeiouáéíóú", r) }

// rhymeKeys returns the word from its last vowel group, from its
// second-to-last vowel group, and the number of vowel groups. Syllabic r/l
// (vlk, krk) are not handled: such words only rhyme weakly or not at all.
func rhymeKeys(w string) (k1, k2 string, n int) {
	r := []rune(w)
	var starts []int // start of each vowel group
	for i := range r {
		if isVowel(r[i]) && (i == 0 || !isVowel(r[i-1])) {
			starts = append(starts, i)
		}
	}
	n = len(starts)
	if n == 0 {
		return "", "", 0
	}
	k1 = string(r[starts[n-1]:])
	if n >= 2 {
		k2 = string(r[starts[n-2]:])
	}
	return k1, k2, n
}

// Reward combines a lexicon reward with the verse rewards:
// Lex*min(lexicon, LexCap) + Rhyme*Rhyme(text) + Form*VerseForm(text).
type Reward struct {
	Lexicon          Lexicon // may be nil
	Lex, Rhyme, Form float32 // weights
	FormOpts         FormOptions
	// LexCap caps the lexicon reward (0 = no cap); without it, piling up
	// word forms ("počítač, počítače, počítačů") outweighs rhyme and form.
	LexCap float32
}

// RewardParts is a reward split into its components (before weighting).
type RewardParts struct {
	Total, Lex, Rhyme, Form float32
}

// Score evaluates text.
func (w Reward) Score(text string) RewardParts {
	var p RewardParts
	if w.Lexicon != nil && w.Lex != 0 {
		p.Lex = w.Lexicon.Reward(text)
		if w.LexCap > 0 {
			p.Lex = min(p.Lex, w.LexCap)
		}
	}
	if w.Rhyme != 0 {
		p.Rhyme = Rhyme(text)
	}
	if w.Form != 0 {
		p.Form = VerseForm(text, w.FormOpts)
	}
	p.Total = w.Lex*p.Lex + w.Rhyme*p.Rhyme + w.Form*p.Form
	return p
}
