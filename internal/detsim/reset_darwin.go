package detsim

import (
	"net"
	"syscall"
	"time"
)

// settle waits until the peer has every byte. macOS loses a reset that is sent
// while data is on its way, and the peer then waits for more.
func settle(c *net.TCPConn) {
	rc, err := c.SyscallConn()
	if err != nil {
		return
	}
	for range 1000 {
		left := 0
		_ = rc.Control(func(fd uintptr) {
			left, _ = syscall.GetsockoptInt(int(fd), syscall.SOL_SOCKET, syscall.SO_NWRITE)
		})
		if left == 0 {
			return
		}
		time.Sleep(50 * time.Microsecond)
	}
}
