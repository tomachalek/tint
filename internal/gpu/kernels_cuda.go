//go:build cuda

package gpu

/*
#include "kernels.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Wrappers for the kernels in kernels.cu. They are asynchronous like Gemm.

func kerr(e C.int, what string) error {
	if e == 0 {
		return nil
	}
	return fmt.Errorf("gpu: %s: %s", what, C.GoString(C.cudaGetErrorString(C.cudaError_t(e))))
}

func fp(b *Buf) *C.float {
	if b == nil {
		return nil
	}
	return (*C.float)(b.p)
}

func ip(b *Buf) *C.int { return (*C.int)(unsafe.Pointer(b.p)) }

// EncoderForward: out[r] = wte[inp[r]] + wpe[r%T]; inp holds int32 ids.
func (d *Device) EncoderForward(out, inp, wte, wpe *Buf, N, T, C int) error {
	return kerr(C.tint_encoder_fwd(fp(out), ip(inp), fp(wte), fp(wpe), C.int(N), C.int(T), C.int(C)), "encoder_fwd")
}

// LayerNormForward normalises each of the N rows of inp.
func (d *Device) LayerNormForward(out, mean, rstd, inp, w, b *Buf, N, C int) error {
	return kerr(C.tint_layernorm_fwd(fp(out), fp(mean), fp(rstd), fp(inp), fp(w), fp(b), C.int(N), C.int(C)), "layernorm_fwd")
}

// AddBias adds b to each of the N rows of out.
func (d *Device) AddBias(out, b *Buf, N, OC int) error {
	return kerr(C.tint_add_bias(fp(out), fp(b), C.int(N), C.int(OC)), "add_bias")
}

// CausalSoftmax scales attention scores and turns them into causal
// attention probabilities, row by row (rows = B*H*T, each of length T).
func (d *Device) CausalSoftmax(att *Buf, rows, T int, scale float32) error {
	return kerr(C.tint_causal_softmax(fp(att), C.int(rows), C.int(T), C.float(scale)), "causal_softmax")
}

// GeluForward applies GELU to n elements.
func (d *Device) GeluForward(out, inp *Buf, n int) error {
	return kerr(C.tint_gelu_fwd(fp(out), fp(inp), C.long(n)), "gelu_fwd")
}

// ResidualForward: out = a + b over n elements.
func (d *Device) ResidualForward(out, a, b *Buf, n int) error {
	return kerr(C.tint_residual_fwd(fp(out), fp(a), fp(b), C.long(n)), "residual_fwd")
}

// SoftmaxXent turns logits [N,V] into probabilities in place and writes
// per-row cross-entropy losses (targets: int32, < 0 = ignored → loss 0).
func (d *Device) SoftmaxXent(logits, losses, targets *Buf, N, V int) error {
	return kerr(C.tint_softmax_xent(fp(logits), fp(losses), ip(targets), C.int(N), C.int(V)), "softmax_xent")
}

// ---- backward pass ----

// XentBackward turns probabilities [N,V] into dlogits in place:
// w[r]·(probs − onehot(target)); rows with target < 0 become 0.
func (d *Device) XentBackward(probs, targets, w *Buf, N, V int) error {
	return kerr(C.tint_xent_bwd(fp(probs), ip(targets), fp(w), C.int(N), C.int(V)), "xent_bwd")
}

// BiasBackward accumulates column sums of dout [N,OC] into db.
func (d *Device) BiasBackward(db, dout *Buf, N, OC int) error {
	return kerr(C.tint_bias_bwd(fp(db), fp(dout), C.int(N), C.int(OC)), "bias_bwd")
}

// LayerNormBackward accumulates into dinp, dw and db.
func (d *Device) LayerNormBackward(dinp, dw, db, dout, inp, w, mean, rstd *Buf, N, C int) error {
	return kerr(C.tint_layernorm_bwd(fp(dinp), fp(dw), fp(db), fp(dout), fp(inp), fp(w), fp(mean), fp(rstd), C.int(N), C.int(C)), "layernorm_bwd")
}

// AttnSoftmaxBackward turns dP into dScores in place (rows = B*H*T).
func (d *Device) AttnSoftmaxBackward(dp, p *Buf, rows, T int, scale float32) error {
	return kerr(C.tint_attn_softmax_bwd(fp(dp), fp(p), C.int(rows), C.int(T), C.float(scale)), "attn_softmax_bwd")
}

// GeluBackward: dinp = gelu'(inp)·dout (overwrites dinp).
func (d *Device) GeluBackward(dinp, inp, dout *Buf, n int) error {
	return kerr(C.tint_gelu_bwd(fp(dinp), fp(inp), fp(dout), C.long(n)), "gelu_bwd")
}

// EncoderBackward accumulates embedding gradients.
func (d *Device) EncoderBackward(dwte, dwpe, dout, inp *Buf, N, T, C int) error {
	return kerr(C.tint_encoder_bwd(fp(dwte), fp(dwpe), fp(dout), ip(inp), C.int(N), C.int(T), C.int(C)), "encoder_bwd")
}

// ---- optimizer ----

// SumSqBlocks is the number of partial sums written by SumSq.
const SumSqBlocks = 512

// SumSq writes SumSqBlocks partial sums of x² into partial.
func (d *Device) SumSq(partial, x *Buf) error {
	return kerr(C.tint_sumsq(fp(partial), C.int(SumSqBlocks), fp(x), C.long(x.Len())), "sumsq")
}

// AdamWParams are the scalars of one AdamW step.
type AdamWParams struct {
	LR, Scale, Beta1, Beta2, B1Corr, B2Corr, Eps, WeightDecay float32
}

// AdamW updates p in place from grad, with moments m, v; decay holds 1 for
// parameters subject to weight decay, 0 otherwise.
func (d *Device) AdamW(p, m, v, grad, decay *Buf, a AdamWParams) error {
	return kerr(C.tint_adamw(fp(p), fp(m), fp(v), fp(grad), fp(decay), C.long(p.Len()),
		C.float(a.LR), C.float(a.Scale), C.float(a.Beta1), C.float(a.Beta2), C.float(a.B1Corr), C.float(a.B2Corr),
		C.float(a.Eps), C.float(a.WeightDecay)), "adamw")
}

// Zero sets the buffer to 0.
func (b *Buf) Zero() error {
	return kerr(C.tint_memset0(fp(b), C.long(b.n)), "memset")
}
