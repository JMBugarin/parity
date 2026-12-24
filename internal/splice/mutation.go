package splice

// Mutation names a deliberate bug used to show that the continuity checker
// catches broken splices. Production builds can only use MutNone; the
// parity_mutation build tag exposes SetMutation for the E1 mutation runs.
type Mutation string

const (
	MutNone Mutation = ""
	// MutResumeOffByOne drops the last committed token from the resume
	// prompt, so the new replica generates it again.
	MutResumeOffByOne Mutation = "resume-off-by-one"
	// MutNoFence forwards chunks from abandoned attempts and leaves their
	// readers running.
	MutNoFence Mutation = "no-fence"
	// MutNaiveText commits every token as soon as it arrives and skips
	// splice-time text verification.
	MutNaiveText Mutation = "naive-text"
	// MutStopPerAttempt restarts stop-string matching on every attempt.
	MutStopPerAttempt Mutation = "stop-per-attempt"
	// MutMaxTokensUnreduced resends the original max_tokens on resume.
	MutMaxTokensUnreduced Mutation = "max-tokens-unreduced"
	// MutUsageLastAttempt counts only the last attempt's tokens in usage.
	MutUsageLastAttempt Mutation = "usage-last-attempt"
	// MutNoMissingSuffix drops text a dead replica held back.
	MutNoMissingSuffix Mutation = "no-missing-suffix"
)

// Mutations lists every mutation in a stable order.
var Mutations = []Mutation{
	MutResumeOffByOne, MutNoFence, MutNaiveText, MutStopPerAttempt,
	MutMaxTokensUnreduced, MutUsageLastAttempt, MutNoMissingSuffix,
}
