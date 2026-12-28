//go:build !darwin

package detsim

import "net"

func settle(*net.TCPConn) {}
