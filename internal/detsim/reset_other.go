//go:build !darwin && !linux

package detsim

func unsent(uintptr) int { return 0 }
