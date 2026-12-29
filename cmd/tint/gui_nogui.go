//go:build nogui

package main

import "errors"

// cmdGUI in a binary built without the GUI (-tags nogui, e.g. for a
// headless server without the X11/Wayland development libraries).
func cmdGUI(args []string) error {
	return errors.New("this binary was built without the GUI (-tags nogui)")
}
