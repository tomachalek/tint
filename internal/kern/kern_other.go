//go:build !amd64

package kern

const haveAsm = false

func gemmKernelAVX(kc int, a, b, c *float32, ldc int) { panic("kern: no asm") }
func dotAVX(x, y []float32) float32                   { panic("kern: no asm") }
func axpyAVX(alpha float32, x, y []float32)           { panic("kern: no asm") }
