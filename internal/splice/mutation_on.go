//go:build parity_mutation

package splice

var mut = MutNone

// SetMutation enables one deliberate bug. Only for E1 mutation runs.
func SetMutation(m Mutation) { mut = m }
