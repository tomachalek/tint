//go:build !cuda

// Package gpumodel runs the tint transformer on an NVIDIA GPU. This build
// has no CUDA support (build with -tags cuda, see "make cuda").
package gpumodel

// Available reports whether GPU support was compiled in.
func Available() bool { return false }
