package detsim

import (
	"syscall"
	"unsafe"
)

// unsent is how many bytes the peer does not have yet.
func unsent(fd uintptr) int {
	var n int32
	_, _, _ = syscall.Syscall(syscall.SYS_IOCTL, fd, syscall.TIOCOUTQ, uintptr(unsafe.Pointer(&n)))
	return int(n)
}
