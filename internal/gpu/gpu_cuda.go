//go:build cuda

// Package gpu runs the heavy linear algebra on an NVIDIA GPU via CUDA and
// cuBLAS (cgo). Build with "-tags cuda" (see "make cuda"); without the tag a
// stub is compiled whose Open reports that CUDA support is missing.
//
// All matrices are row-major float32, with the same conventions as
// kern.Gemm, so GPU results can be checked directly against the CPU code.
//
// The CUDA include and library directories come from CGO_CFLAGS and
// CGO_LDFLAGS, which the Makefile sets from its CUDA variable.
package gpu

/*
#cgo LDFLAGS: -L${SRCDIR} -ltintcuda -lcublas -lcudart -lstdc++
#include <cuda_runtime.h>
#include <cublas_v2.h>

static const char *cuErr(cudaError_t e) { return cudaGetErrorString(e); }
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Available reports whether the binary was built with CUDA support.
func Available() bool { return true }

// Device is an open GPU with a cuBLAS handle.
type Device struct {
	h    C.cublasHandle_t
	name string
	mem  int64
	tf32 bool
}

func cudaErr(e C.cudaError_t, what string) error {
	if e == C.cudaSuccess {
		return nil
	}
	return fmt.Errorf("gpu: %s: %s", what, C.GoString(C.cuErr(e)))
}

func blasErr(s C.cublasStatus_t, what string) error {
	if s == C.CUBLAS_STATUS_SUCCESS {
		return nil
	}
	return fmt.Errorf("gpu: %s: cublas status %d", what, int(s))
}

// Open initialises GPU 0.
func Open() (*Device, error) {
	var n C.int
	if err := cudaErr(C.cudaGetDeviceCount(&n), "cudaGetDeviceCount"); err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, fmt.Errorf("gpu: no CUDA device found")
	}
	if err := cudaErr(C.cudaSetDevice(0), "cudaSetDevice"); err != nil {
		return nil, err
	}
	var prop C.struct_cudaDeviceProp
	if err := cudaErr(C.cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties"); err != nil {
		return nil, err
	}
	d := &Device{
		name: C.GoString(&prop.name[0]),
		mem:  int64(prop.totalGlobalMem),
	}
	if err := blasErr(C.cublasCreate(&d.h), "cublasCreate"); err != nil {
		return nil, err
	}
	return d, nil
}

// Name returns the GPU model name.
func (d *Device) Name() string { return d.name }

// Memory returns the total GPU memory in bytes.
func (d *Device) Memory() int64 { return d.mem }

// Close releases the cuBLAS handle.
func (d *Device) Close() {
	if d.h != nil {
		C.cublasDestroy(d.h)
		d.h = nil
	}
}

// SetTF32 enables TF32 tensor-core math for Gemm: inputs are rounded to a
// 10-bit mantissa (accumulation stays float32). Much faster, slightly less
// precise — the usual choice for training.
func (d *Device) SetTF32(on bool) error {
	mode := C.cublasMath_t(C.CUBLAS_DEFAULT_MATH)
	if on {
		mode = C.CUBLAS_TF32_TENSOR_OP_MATH
	}
	if err := blasErr(C.cublasSetMathMode(d.h, mode), "cublasSetMathMode"); err != nil {
		return err
	}
	d.tf32 = on
	return nil
}

// TF32 reports whether TF32 math is enabled.
func (d *Device) TF32() bool { return d.tf32 }

// Sync waits until all queued GPU work has finished.
func (d *Device) Sync() error {
	return cudaErr(C.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
}

// Buf is a float32 array in GPU memory. A Buf returned by Slice is a view
// into its parent and must not be freed.
type Buf struct {
	p    unsafe.Pointer
	n    int
	view bool
}

// Alloc allocates n float32s of GPU memory (contents undefined).
func (d *Device) Alloc(n int) (*Buf, error) {
	var p unsafe.Pointer
	if err := cudaErr(C.cudaMalloc(&p, C.size_t(n*4)), fmt.Sprintf("cudaMalloc(%d floats)", n)); err != nil {
		return nil, err
	}
	return &Buf{p: p, n: n}, nil
}

// Len returns the number of float32s.
func (b *Buf) Len() int { return b.n }

// At returns a view from element off to the end.
func (b *Buf) At(off int) *Buf { return b.Slice(off, b.n-off) }

// Slice returns a view of elements [off, off+n).
func (b *Buf) Slice(off, n int) *Buf {
	if off < 0 || n < 0 || off+n > b.n {
		panic(fmt.Sprintf("gpu: slice [%d:%d] of buffer with %d elements", off, off+n, b.n))
	}
	return &Buf{p: unsafe.Add(b.p, off*4), n: n, view: true}
}

// Free releases the memory. Freeing a view is a no-op.
func (b *Buf) Free() {
	if b.p != nil && !b.view {
		C.cudaFree(b.p)
	}
	b.p = nil
}

// Upload copies src (len(src) <= Len) to the start of the buffer.
func (b *Buf) Upload(src []float32) error {
	if len(src) > b.n {
		return fmt.Errorf("gpu: upload of %d floats into buffer of %d", len(src), b.n)
	}
	if len(src) == 0 {
		return nil
	}
	return cudaErr(C.cudaMemcpy(b.p, unsafe.Pointer(&src[0]), C.size_t(len(src)*4), C.cudaMemcpyHostToDevice), "upload")
}

// UploadInt32 copies int32 data (e.g. token ids) into the buffer; kernels
// read it as int. Elements are 4 bytes either way.
func (b *Buf) UploadInt32(src []int32) error {
	if len(src) > b.n {
		return fmt.Errorf("gpu: upload of %d ints into buffer of %d", len(src), b.n)
	}
	if len(src) == 0 {
		return nil
	}
	return cudaErr(C.cudaMemcpy(b.p, unsafe.Pointer(&src[0]), C.size_t(len(src)*4), C.cudaMemcpyHostToDevice), "upload")
}

// Download copies the start of the buffer into dst (len(dst) <= Len).
func (b *Buf) Download(dst []float32) error {
	if len(dst) > b.n {
		return fmt.Errorf("gpu: download of %d floats from buffer of %d", len(dst), b.n)
	}
	if len(dst) == 0 {
		return nil
	}
	return cudaErr(C.cudaMemcpy(unsafe.Pointer(&dst[0]), b.p, C.size_t(len(dst)*4), C.cudaMemcpyDeviceToHost), "download")
}

// Gemm computes C = op(A)·op(B) (or C += … when accumulate is set) with the
// same row-major conventions as kern.Gemm: op(A) is m×k, op(B) is k×n,
// C is m×n, and lda/ldb/ldc are row strides. The call is asynchronous; use
// Sync or Download to wait for the result.
func (d *Device) Gemm(tA, tB bool, m, n, k int, a *Buf, lda int, b *Buf, ldb int, c *Buf, ldc int, accumulate bool) error {
	if m == 0 || n == 0 {
		return nil
	}
	// A row-major matrix is its transpose in column-major order, so the
	// row-major product C = op(A)·op(B) is the column-major product
	// Cᵀ = op(B)ᵀ·op(A)ᵀ: swap the operands and pass the same op flags.
	opA, opB := C.cublasOperation_t(C.CUBLAS_OP_N), C.cublasOperation_t(C.CUBLAS_OP_N)
	if tA {
		opA = C.CUBLAS_OP_T
	}
	if tB {
		opB = C.CUBLAS_OP_T
	}
	alpha, beta := C.float(1), C.float(0)
	if accumulate {
		beta = 1
	}
	return blasErr(C.cublasSgemm(d.h, opB, opA, C.int(n), C.int(m), C.int(k),
		&alpha, (*C.float)(b.p), C.int(ldb), (*C.float)(a.p), C.int(lda),
		&beta, (*C.float)(c.p), C.int(ldc)), "cublasSgemm")
}

// GemmStridedBatched runs batch independent Gemms; operand i starts
// strideX elements after operand i-1 (same conventions as Gemm).
func (d *Device) GemmStridedBatched(tA, tB bool, m, n, k int, a *Buf, lda, strideA int, b *Buf, ldb, strideB int,
	c *Buf, ldc, strideC, batch int, accumulate bool) error {
	if m == 0 || n == 0 || batch == 0 {
		return nil
	}
	opA, opB := C.cublasOperation_t(C.CUBLAS_OP_N), C.cublasOperation_t(C.CUBLAS_OP_N)
	if tA {
		opA = C.CUBLAS_OP_T
	}
	if tB {
		opB = C.CUBLAS_OP_T
	}
	alpha, beta := C.float(1), C.float(0)
	if accumulate {
		beta = 1
	}
	return blasErr(C.cublasSgemmStridedBatched(d.h, opB, opA, C.int(n), C.int(m), C.int(k),
		&alpha, (*C.float)(b.p), C.int(ldb), C.longlong(strideB), (*C.float)(a.p), C.int(lda), C.longlong(strideA),
		&beta, (*C.float)(c.p), C.int(ldc), C.longlong(strideC), C.int(batch)), "cublasSgemmStridedBatched")
}
