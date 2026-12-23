// Host wrappers implemented in kernels.cu. Each returns a cudaError_t.
#include <cuda_runtime.h>

int tint_encoder_fwd(float *out, const int *inp, const float *wte, const float *wpe, int N, int T, int C);
int tint_layernorm_fwd(float *out, float *mean, float *rstd, const float *inp, const float *w, const float *b, int N, int C);
int tint_add_bias(float *out, const float *b, int N, int OC);
int tint_causal_softmax(float *att, int rows, int T, float scale);
int tint_gelu_fwd(float *out, const float *inp, long n);
int tint_residual_fwd(float *out, const float *a, const float *b, long n);
int tint_softmax_xent(float *logits, float *losses, const int *targets, int N, int V);
int tint_xent_bwd(float *probs, const int *targets, const float *w, int N, int V);
int tint_bias_bwd(float *db, const float *dout, int N, int OC);
int tint_layernorm_bwd(float *dinp, float *dw, float *db, const float *dout, const float *inp, const float *w, const float *mean, const float *rstd, int N, int C);
int tint_attn_softmax_bwd(float *dp, const float *p, int rows, int T, float scale);
int tint_gelu_bwd(float *dinp, const float *inp, const float *dout, long n);
int tint_encoder_bwd(float *dwte, float *dwpe, const float *dout, const int *inp, int N, int T, int C);
int tint_sumsq(float *partial, int nblocks, const float *x, long n);
int tint_adamw(float *p, float *m, float *v, const float *g, const float *decay, long n, float lr, float scale, float b1, float b2, float b1c, float b2c, float eps, float wd);
int tint_memset0(float *p, long n);
