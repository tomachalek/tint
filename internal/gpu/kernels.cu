// CUDA kernels for the transformer layers that are not matrix products
// (those go to cuBLAS). Each kernel mirrors a CPU function in
// internal/model/layers.go; shapes follow llm.c: N = B*T rows, row-major.
//
// Built into libtintcuda.a by "make cuda" (nvcc) and linked via cgo.
// Every host wrapper returns a cudaError_t (0 = success) as int.

#include <cuda_runtime.h>
#include <math.h>

#define WARP 32
#define BLOCK 256

static inline int cdiv(long a, long b) { return (int)((a + b - 1) / b); }

__device__ __forceinline__ float warpSum(float v) {
	for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
	return v;
}

__device__ __forceinline__ float warpMax(float v) {
	for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
	return v;
}

// blockReduce combines v over the whole block (sum or max); every thread
// gets the result. sh must hold at least blockDim.x/32 floats.
__device__ float blockReduce(float v, float *sh, bool isMax) {
	v = isMax ? warpMax(v) : warpSum(v);
	int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
	__syncthreads(); // sh may still be read from a previous call
	if (lane == 0) sh[w] = v;
	__syncthreads();
	if (w == 0) {
		v = lane < nw ? sh[lane] : (isMax ? -INFINITY : 0.0f);
		v = isMax ? warpMax(v) : warpSum(v);
		if (lane == 0) sh[0] = v;
	}
	__syncthreads();
	return sh[0];
}

// ---- encoder: out[r] = wte[inp[r]] + wpe[r % T] ----

__global__ void encoder_fwd_k(float *out, const int *inp, const float *wte, const float *wpe, int N, int T, int C) {
	long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= (long)N * C) return;
	int r = idx / C, i = idx % C;
	out[idx] = wte[(long)inp[r] * C + i] + wpe[(long)(r % T) * C + i];
}

// ---- layer norm: one warp per row ----

__global__ void layernorm_fwd_k(float *out, float *mean, float *rstd, const float *inp,
                                const float *w, const float *b, int N, int C) {
	int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
	if (row >= N) return;
	const float *x = inp + (long)row * C;
	float s = 0;
	for (int i = lane; i < C; i += WARP) s += x[i];
	float m = warpSum(s) / C;
	float v = 0;
	for (int i = lane; i < C; i += WARP) {
		float d = x[i] - m;
		v += d * d;
	}
	float rs = rsqrtf(warpSum(v) / C + 1e-5f);
	float *o = out + (long)row * C;
	for (int i = lane; i < C; i += WARP) o[i] = (x[i] - m) * rs * w[i] + b[i];
	if (lane == 0) {
		mean[row] = m;
		rstd[row] = rs;
	}
}

// ---- bias: out[r, j] += b[j] ----

__global__ void add_bias_k(float *out, const float *b, int N, int OC) {
	long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < (long)N * OC) out[idx] += b[idx % OC];
}

// ---- causal softmax over attention scores [B,H,T,T]: one warp per row ----

__global__ void causal_softmax_k(float *att, int rows, int T, float scale) {
	int r = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
	if (r >= rows) return;
	float *row = att + (long)r * T;
	int t = r % T; // query position: may attend to 0..t
	float mx = -INFINITY;
	for (int j = lane; j <= t; j += WARP) mx = fmaxf(mx, row[j] * scale);
	mx = warpMax(mx);
	float s = 0;
	for (int j = lane; j <= t; j += WARP) {
		float e = expf(row[j] * scale - mx);
		row[j] = e;
		s += e;
	}
	float inv = 1.0f / warpSum(s);
	for (int j = lane; j < T; j += WARP) row[j] = j <= t ? row[j] * inv : 0.0f;
}

// ---- GELU (tanh approximation) ----

#define GELU_K 0.7978845608028654f

__global__ void gelu_fwd_k(float *out, const float *inp, long n) {
	long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	float x = inp[i];
	out[i] = 0.5f * x * (1.0f + tanhf(GELU_K * (x + 0.044715f * x * x * x)));
}

// ---- residual: out = a + b ----

__global__ void residual_fwd_k(float *out, const float *a, const float *b, long n) {
	long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = a[i] + b[i];
}

// ---- softmax + cross entropy over the vocabulary, in place ----
// logits [N,V] become probabilities; losses[r] = -log p[target] (0 for
// targets < 0). One block per row.

__global__ void softmax_xent_k(float *logits, float *losses, const int *targets, int N, int V) {
	__shared__ float sh[BLOCK / WARP];
	float *x = logits + (long)blockIdx.x * V;
	float mx = -INFINITY;
	for (int i = threadIdx.x; i < V; i += blockDim.x) mx = fmaxf(mx, x[i]);
	mx = blockReduce(mx, sh, true);
	float s = 0;
	for (int i = threadIdx.x; i < V; i += blockDim.x) s += expf(x[i] - mx);
	s = blockReduce(s, sh, false);
	if (threadIdx.x == 0) {
		int y = targets[blockIdx.x];
		// log p[y] = x[y] - mx - log(sum), clamped like the CPU (p >= 1e-30)
		losses[blockIdx.x] = y < 0 ? 0.0f : fminf(-(x[y] - mx - logf(s)), 69.0776f);
	}
	__syncthreads(); // x[y] read before it is overwritten
	float inv = 1.0f / s;
	for (int i = threadIdx.x; i < V; i += blockDim.x) x[i] = expf(x[i] - mx) * inv;
}

// ======================= backward pass =======================

// ---- cross entropy: probs [N,V] become dlogits = w[r]*(probs - onehot) ----

__global__ void xent_bwd_k(float *probs, const int *targets, const float *w, int N, int V) {
	long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= (long)N * V) return;
	int r = idx / V, i = idx % V, y = targets[r];
	float wr = y < 0 ? 0.0f : w[r];
	float g = probs[idx] * wr;
	if (i == y) g -= wr;
	probs[idx] = g;
}

// ---- bias gradient: db[j] += sum_r dout[r, j] ----
// block (32 columns × 8 row lanes); grid.y splits the rows, combined by atomics

__global__ void bias_bwd_k(float *db, const float *dout, int N, int OC) {
	__shared__ float sh[8][33];
	int col = blockIdx.x * 32 + threadIdx.x;
	float s = 0;
	if (col < OC)
		for (int r = blockIdx.y * 8 + threadIdx.y; r < N; r += gridDim.y * 8) s += dout[(long)r * OC + col];
	sh[threadIdx.y][threadIdx.x] = s;
	__syncthreads();
	if (threadIdx.y == 0 && col < OC) {
		float t = 0;
		for (int k = 0; k < 8; k++) t += sh[k][threadIdx.x];
		atomicAdd(&db[col], t);
	}
}

// ---- layer norm backward: dinp += ..., dw += ..., db += ... ----
// one warp per row; each block accumulates dw/db in shared memory first

__global__ void layernorm_bwd_k(float *dinp, float *dw, float *db, const float *dout, const float *inp,
                                const float *w, const float *mean, const float *rstd, int N, int C) {
	extern __shared__ float sh[];
	float *sdw = sh, *sdb = sh + C;
	for (int i = threadIdx.x; i < C; i += blockDim.x) sdw[i] = sdb[i] = 0;
	__syncthreads();
	int wpb = blockDim.x / WARP, lane = threadIdx.x % WARP;
	for (int row = blockIdx.x * wpb + threadIdx.x / WARP; row < N; row += gridDim.x * wpb) {
		const float *x = inp + (long)row * C, *d = dout + (long)row * C;
		float m = mean[row], s = rstd[row];
		float dnMean = 0, dnNormMean = 0;
		for (int i = lane; i < C; i += WARP) {
			float norm = (x[i] - m) * s, dn = w[i] * d[i];
			dnMean += dn;
			dnNormMean += dn * norm;
		}
		dnMean = warpSum(dnMean) / C;
		dnNormMean = warpSum(dnNormMean) / C;
		float *di = dinp + (long)row * C;
		for (int i = lane; i < C; i += WARP) {
			float norm = (x[i] - m) * s, dn = w[i] * d[i];
			atomicAdd(&sdb[i], d[i]);
			atomicAdd(&sdw[i], norm * d[i]);
			di[i] += (dn - dnMean - norm * dnNormMean) * s;
		}
	}
	__syncthreads();
	for (int i = threadIdx.x; i < C; i += blockDim.x) {
		atomicAdd(&dw[i], sdw[i]);
		atomicAdd(&db[i], sdb[i]);
	}
}

// ---- attention softmax backward, in place on dP [B,H,T,T]: one warp per row
// dS = P * (dP - sum(P*dP)) * scale on the causal part, 0 above it

__global__ void attn_softmax_bwd_k(float *dp, const float *p, int rows, int T, float scale) {
	int r = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
	if (r >= rows) return;
	int t = r % T;
	const float *pr = p + (long)r * T;
	float *dr = dp + (long)r * T;
	float dot = 0;
	for (int j = lane; j <= t; j += WARP) dot += pr[j] * dr[j];
	dot = warpSum(dot);
	for (int j = lane; j < T; j += WARP) dr[j] = j <= t ? pr[j] * (dr[j] - dot) * scale : 0.0f;
}

// ---- GELU backward: dinp = gelu'(inp) * dout (overwrites) ----

__global__ void gelu_bwd_k(float *dinp, const float *inp, const float *dout, long n) {
	long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	float x = inp[i];
	float th = tanhf(GELU_K * (x + 0.044715f * x * x * x));
	float sech2 = 1.0f - th * th;
	float g = 0.5f * (1.0f + th) + 0.5f * x * sech2 * GELU_K * (1.0f + 3.0f * 0.044715f * x * x);
	dinp[i] = g * dout[i];
}

// ---- encoder backward: dwte[inp[r]] += dout[r], dwpe[r%T] += dout[r] ----

__global__ void encoder_bwd_k(float *dwte, float *dwpe, const float *dout, const int *inp, int N, int T, int C) {
	long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= (long)N * C) return;
	int r = idx / C, i = idx % C;
	float d = dout[idx];
	atomicAdd(&dwte[(long)inp[r] * C + i], d);
	atomicAdd(&dwpe[(long)(r % T) * C + i], d);
}

// ======================= optimizer =======================

// ---- partial sums of squares (one per block) for the gradient norm ----

__global__ void sumsq_k(float *partial, const float *x, long n) {
	__shared__ float sh[BLOCK / WARP];
	float s = 0;
	for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) s += x[i] * x[i];
	s = blockReduce(s, sh, false);
	if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// ---- AdamW, as model.AdamW.Update; decay[i] is 1 for decayed tensors ----

__global__ void adamw_k(float *p, float *mom, float *var, const float *grad, const float *decay, long n,
                        float lr, float scale, float b1, float b2, float b1c, float b2c, float eps, float wd) {
	long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	float g = grad[i] * scale;
	float m = b1 * mom[i] + (1.0f - b1) * g;
	float v = b2 * var[i] + (1.0f - b2) * g * g;
	mom[i] = m;
	var[i] = v;
	float mh = m / b1c, vh = v / b2c;
	p[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * decay[i] * p[i]);
}

// ---- host wrappers ----

extern "C" {

int tint_encoder_fwd(float *out, const int *inp, const float *wte, const float *wpe, int N, int T, int C) {
	encoder_fwd_k<<<cdiv((long)N * C, BLOCK), BLOCK>>>(out, inp, wte, wpe, N, T, C);
	return cudaGetLastError();
}

int tint_layernorm_fwd(float *out, float *mean, float *rstd, const float *inp, const float *w, const float *b, int N, int C) {
	layernorm_fwd_k<<<cdiv((long)N * WARP, BLOCK), BLOCK>>>(out, mean, rstd, inp, w, b, N, C);
	return cudaGetLastError();
}

int tint_add_bias(float *out, const float *b, int N, int OC) {
	add_bias_k<<<cdiv((long)N * OC, BLOCK), BLOCK>>>(out, b, N, OC);
	return cudaGetLastError();
}

int tint_causal_softmax(float *att, int rows, int T, float scale) {
	causal_softmax_k<<<cdiv((long)rows * WARP, BLOCK), BLOCK>>>(att, rows, T, scale);
	return cudaGetLastError();
}

int tint_gelu_fwd(float *out, const float *inp, long n) {
	gelu_fwd_k<<<cdiv(n, BLOCK), BLOCK>>>(out, inp, n);
	return cudaGetLastError();
}

int tint_residual_fwd(float *out, const float *a, const float *b, long n) {
	residual_fwd_k<<<cdiv(n, BLOCK), BLOCK>>>(out, a, b, n);
	return cudaGetLastError();
}

int tint_softmax_xent(float *logits, float *losses, const int *targets, int N, int V) {
	softmax_xent_k<<<N, BLOCK>>>(logits, losses, targets, N, V);
	return cudaGetLastError();
}

int tint_xent_bwd(float *probs, const int *targets, const float *w, int N, int V) {
	xent_bwd_k<<<cdiv((long)N * V, BLOCK), BLOCK>>>(probs, targets, w, N, V);
	return cudaGetLastError();
}

int tint_bias_bwd(float *db, const float *dout, int N, int OC) {
	dim3 grid(cdiv(OC, 32), min(64, cdiv(N, 8)));
	bias_bwd_k<<<grid, dim3(32, 8)>>>(db, dout, N, OC);
	return cudaGetLastError();
}

int tint_layernorm_bwd(float *dinp, float *dw, float *db, const float *dout, const float *inp,
                       const float *w, const float *mean, const float *rstd, int N, int C) {
	int grid = min(256, cdiv(N, BLOCK / WARP));
	layernorm_bwd_k<<<grid, BLOCK, 2 * C * sizeof(float)>>>(dinp, dw, db, dout, inp, w, mean, rstd, N, C);
	return cudaGetLastError();
}

int tint_attn_softmax_bwd(float *dp, const float *p, int rows, int T, float scale) {
	attn_softmax_bwd_k<<<cdiv((long)rows * WARP, BLOCK), BLOCK>>>(dp, p, rows, T, scale);
	return cudaGetLastError();
}

int tint_gelu_bwd(float *dinp, const float *inp, const float *dout, long n) {
	gelu_bwd_k<<<cdiv(n, BLOCK), BLOCK>>>(dinp, inp, dout, n);
	return cudaGetLastError();
}

int tint_encoder_bwd(float *dwte, float *dwpe, const float *dout, const int *inp, int N, int T, int C) {
	encoder_bwd_k<<<cdiv((long)N * C, BLOCK), BLOCK>>>(dwte, dwpe, dout, inp, N, T, C);
	return cudaGetLastError();
}

int tint_sumsq(float *partial, int nblocks, const float *x, long n) {
	sumsq_k<<<nblocks, BLOCK>>>(partial, x, n);
	return cudaGetLastError();
}

int tint_adamw(float *p, float *m, float *v, const float *g, const float *decay, long n,
               float lr, float scale, float b1, float b2, float b1c, float b2c, float eps, float wd) {
	adamw_k<<<cdiv(n, BLOCK), BLOCK>>>(p, m, v, g, decay, n, lr, scale, b1, b2, b1c, b2c, eps, wd);
	return cudaGetLastError();
}

int tint_memset0(float *p, long n) {
	return cudaMemset(p, 0, n * sizeof(float));
}

} // extern "C"
