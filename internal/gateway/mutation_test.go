//go:build parity_mutation

package gateway_test

import (
	"github.com/JMBugarin/parity/internal/splice"
	"os"
)

// Each process runs one mutation so it cannot leak into another case.
func init() {
	name := splice.Mutation(os.Getenv("PARITY_MUTATION"))
	if name == splice.MutNone {
		return
	}
	for _, m := range splice.Mutations {
		if name == m {
			splice.SetMutation(m)
			mutated = true
			return
		}
	}
	panic("unknown mutation")
}
