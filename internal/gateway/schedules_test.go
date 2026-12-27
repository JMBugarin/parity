//go:build parity_e1

package gateway_test

import (
	"fmt"
	"math/rand"
	"testing"
)

func TestSchedules(t *testing.T) {
	c := cluster(t)
	r := rand.New(rand.NewSource(27))
	for i := 0; i < 10000; i++ {
		length := 32 + r.Intn(65)
		at := 1 + r.Intn(length-1)
		fault := fmt.Sprintf("1:die@%d", at)
		switch i % 10 {
		case 1, 2, 3, 4:
			fault = fmt.Sprintf("1:%s@%d", []string{"cut", "eof", "err", "abort"}[i%10-1], at)
		case 5:
			fault = "1:5xx"
		case 6:
			fault = fmt.Sprintf("1:die@%d;2:die@%d", 1+at/2, 1+length/4)
		case 7:
			fault = fmt.Sprintf("1:holdback,die@%d", at)
		case 8:
			fault = "*:chunk=3;" + fault
		case 9:
			fault = "*:drip/1ms;" + fault
		}
		if i%100 == 99 {
			fault = fmt.Sprintf("1:stall@%d/1s", at)
		}
		k := call{content: fmt.Sprintf("fox 🦊 日本 %d", i), maxTokens: length, stream: true, ignoreEOS: true, fault: fault}
		if !t.Run(fmt.Sprint(i), func(t *testing.T) { checkAgainstReference(t, c, k) }) {
			return
		}
	}
}
