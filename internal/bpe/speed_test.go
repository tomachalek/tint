package bpe

import (
	"math/rand/v2"
	"os"
	"testing"
	"time"
)

// TestTrainSpeed checks BPE training on a realistic number of word types.
// Run with: TINT_SLOW=1 go test -run TrainSpeed -v ./internal/bpe
func TestTrainSpeed(t *testing.T) {
	if os.Getenv("TINT_SLOW") == "" {
		t.Skip("set TINT_SLOW=1 to run")
	}
	r := rand.New(rand.NewPCG(1, 2))
	letters := []rune("aábcčdďeéěfghiíjklmnňoópqrřsštťuúůvwxyýzž")
	stems := make([]string, 60000)
	for i := range stems {
		n := 2 + r.IntN(6)
		rs := make([]rune, n)
		for j := range rs {
			rs[j] = letters[r.IntN(len(letters))]
		}
		stems[i] = string(rs)
	}
	ends := []string{"", "a", "u", "em", "ou", "ách", "ami", "y", "ové", "ého", "ému", "ým", "í", "ích"}
	c := Counter{}
	z := rand.NewZipf(r, 1.1, 1, uint64(len(stems)-1))
	for i := 0; i < 20_000_000; i++ {
		w := " " + stems[z.Uint64()] + ends[r.IntN(len(ends))]
		c[w]++
	}
	t.Logf("%d distinct pre-tokens", len(c))
	start := time.Now()
	tok := Train(c, 4096, []string{DocToken}, 2, nil)
	t.Logf("trained %d merges in %v", len(tok.Merges), time.Since(start))
}
