//go:build !cuda

package steer

import "errors"

func newGPURL(*RL, bool) (rlEngine, error) {
	return nil, errors.New("steer: this tint binary was built without GPU support (build it with \"make cuda\")")
}
