//go:build !cuda

package train

import "errors"

func newGPUBackend(*Trainer, bool) (backend, error) {
	return nil, errors.New("train: this tint binary was built without GPU support (build it with \"make cuda\")")
}
