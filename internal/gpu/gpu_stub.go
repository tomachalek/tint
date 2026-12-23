//go:build !cuda

package gpu

import "errors"

var errNoCUDA = errors.New("gpu: tint was built without CUDA support (build with -tags cuda, see \"make cuda\")")

// Available reports whether the binary was built with CUDA support.
func Available() bool { return false }

// Device is a placeholder in builds without CUDA.
type Device struct{}

// Buf is a placeholder in builds without CUDA.
type Buf struct{}

// Open always fails in builds without CUDA.
func Open() (*Device, error) { return nil, errNoCUDA }

func (d *Device) Name() string            { return "" }
func (d *Device) Memory() int64           { return 0 }
func (d *Device) Close()                  {}
func (d *Device) SetTF32(bool) error      { return errNoCUDA }
func (d *Device) TF32() bool              { return false }
func (d *Device) Sync() error             { return errNoCUDA }
func (d *Device) Alloc(int) (*Buf, error) { return nil, errNoCUDA }
func (b *Buf) Len() int                   { return 0 }
func (b *Buf) Slice(int, int) *Buf        { return b }
func (b *Buf) Free()                      {}
func (b *Buf) Upload([]float32) error     { return errNoCUDA }
func (b *Buf) Download([]float32) error   { return errNoCUDA }
func (d *Device) Gemm(bool, bool, int, int, int, *Buf, int, *Buf, int, *Buf, int, bool) error {
	return errNoCUDA
}
