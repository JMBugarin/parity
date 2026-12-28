package detsim

import "syscall"

// unsent is how many bytes the peer does not have yet.
func unsent(fd uintptr) int {
	n, _ := syscall.GetsockoptInt(int(fd), syscall.SOL_SOCKET, syscall.SO_NWRITE)
	return n
}
