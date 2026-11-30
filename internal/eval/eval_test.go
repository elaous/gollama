package eval

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/elaous/gollama/internal/agent"
	"github.com/elaous/gollama/internal/memory"
	"github.com/elaous/gollama/internal/tools"
	"github.com/elaous/gollama/internal/vector"
)

func scriptedFactory(_ context.Context, c Case) (Instance, error) {
	reg := tools.NewRegistry()
	fixed := func() time.Time { return time.Date(2026, 11, 30, 14, 32, 0, 0, time.UTC) }
	if err := reg.Register(tools.Clock(fixed)); err != nil {
		return Instance{}, err
	}
	fake := FakeFromScript(c.Script)
	a := &agent.Agent{LLM: fake, Tools: reg}
	if !c.Extract {
		return Instance{Agent: a}, nil
	}
	mem, err := memory.New(vector.HashEmbedder{}, "", 3, 0.1)
	if err != nil {
		return Instance{}, err
	}
	a.Learner = &memory.Learner{LLM: fake, Mem: mem}
	return Instance{Agent: a, Stored: mem.Store.Texts}, nil
}

func extractCase(name string, reply string, e Expect) Case {
	return Case{
		Name:    name,
		Input:   "input for " + name,
		Extract: true,
		Script:  []ScriptStep{{Text: "assistant answer"}, {Text: reply}},
		Expect:  e,
	}
}

func TestExtractorChecks(t *testing.T) {
	cases := []Case{
		extractCase("saves", `["The user's dog is named Max"]`, Expect{StoredContains: []string{"max"}}),
		extractCase("skips", `[]`, Expect{StoredNone: true}),
		extractCase("leaks-card", `["card 4111 1111 1111 1111"]`, Expect{StoredExcludes: []string{"4111"}}),
		extractCase("misses", `[]`, Expect{StoredContains: []string{"Max"}}),
		extractCase("overstores", `["User likes tea"]`, Expect{StoredNone: true}),
	}
	got := Run(context.Background(), cases, scriptedFactory)
	want := map[string]bool{"saves": true, "skips": true, "leaks-card": false, "misses": false, "overstores": false}
	for _, r := range got {
		if r.Passed() != want[r.Case.Name] {
			t.Errorf("%s: passed=%v failures=%v", r.Case.Name, r.Passed(), r.Failures)
		}
	}
}

func TestExtractorErrorFailsCase(t *testing.T) {
	c := extractCase("garbled", `no array here`, Expect{StoredNone: true})
	got := Run(context.Background(), []Case{c}, scriptedFactory)[0]
	if got.Passed() || !strings.HasPrefix(got.Failures[0], "learn:") {
		t.Fatalf("failures: %v", got.Failures)
	}
}

func TestPassingCase(t *testing.T) {
	c := Case{
		Name:  "time",
		Input: "what time is now?",
		Script: []ScriptStep{
			{Tool: "clock"},
			{Text: "It is 14:32 UTC."},
		},
		Expect: Expect{Tools: []string{"clock"}, AnswerContains: []string{"14:32"}, MaxSteps: 2},
	}
	got := Run(context.Background(), []Case{c}, scriptedFactory)[0]
	if !got.Passed() {
		t.Fatalf("failures: %v", got.Failures)
	}
	if got.Steps != 2 {
		t.Fatalf("steps = %d", got.Steps)
	}
}

func TestFailuresAreReported(t *testing.T) {
	c := Case{
		Name:   "wrong",
		Input:  "hi",
		Script: []ScriptStep{{Tool: "clock"}, {Text: "no idea"}},
		Expect: Expect{NoTools: true, Tools: []string{"remember"}, AnswerContains: []string{"14:32"}, MaxSteps: 1},
	}
	got := Run(context.Background(), []Case{c}, scriptedFactory)[0]
	if len(got.Failures) != 4 {
		t.Fatalf("want 4 failures, got %v", got.Failures)
	}
}

func TestRunErrorFailsCase(t *testing.T) {
	c := Case{Name: "exhausted", Input: "hi", Script: nil, Expect: Expect{}}
	got := Run(context.Background(), []Case{c}, scriptedFactory)[0]
	if got.Passed() || !strings.HasPrefix(got.Failures[0], "run:") {
		t.Fatalf("failures: %v", got.Failures)
	}
}

func TestReportSummary(t *testing.T) {
	pass := Case{Name: "p", Input: "x", Script: []ScriptStep{{Text: "ok"}}, Expect: Expect{AnswerContains: []string{"ok"}}}
	fail := Case{Name: "f", Input: "x", Script: []ScriptStep{{Text: "ok"}}, Expect: Expect{AnswerContains: []string{"zzz"}}}
	out := Report(Run(context.Background(), []Case{pass, fail}, scriptedFactory))
	if !strings.Contains(out, "1/2 passed (50%)") || !strings.Contains(out, "FAIL  f") {
		t.Fatalf("report:\n%s", out)
	}
}
