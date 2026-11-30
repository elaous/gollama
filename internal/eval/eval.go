package eval

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/elaous/gollama/internal/agent"
	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/memory"
)

type ScriptStep struct {
	Text string          `json:"text,omitempty"`
	Tool string          `json:"tool,omitempty"`
	Args json.RawMessage `json:"args,omitempty"`
}

type Expect struct {
	Tools          []string `json:"tools,omitempty"`
	NoTools        bool     `json:"no_tools,omitempty"`
	AnswerContains []string `json:"answer_contains,omitempty"`
	MaxSteps       int      `json:"max_steps,omitempty"`
	StoredContains []string `json:"stored_contains,omitempty"`
	StoredExcludes []string `json:"stored_excludes,omitempty"`
	StoredNone     bool     `json:"stored_none,omitempty"`
}

type Case struct {
	Name    string       `json:"name"`
	Setup   []string     `json:"setup,omitempty"`
	Input   string       `json:"input"`
	Extract bool         `json:"extract,omitempty"`
	Script  []ScriptStep `json:"script,omitempty"`
	Expect  Expect       `json:"expect"`
}

type Result struct {
	Case     Case
	Answer   string
	Tools    []string
	Stored   []string
	Steps    int
	Usage    llm.Usage
	Duration time.Duration
	Failures []string
}

func (r Result) Passed() bool { return len(r.Failures) == 0 }

type Instance struct {
	Agent  *agent.Agent
	Stored func() []string
}

type Factory func(ctx context.Context, c Case) (Instance, error)

func LoadCases(path string) ([]Case, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cases []Case
	if err := json.Unmarshal(data, &cases); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	return cases, nil
}

func FakeFromScript(script []ScriptStep) *llm.Fake {
	resps := make([]llm.Response, len(script))
	for i, s := range script {
		resps[i] = llm.Response{Text: s.Text}
		if s.Tool != "" {
			args := s.Args
			if args == nil {
				args = json.RawMessage(`{}`)
			}
			resps[i].ToolCalls = []llm.ToolCall{{ID: fmt.Sprintf("call_%d", i), Name: s.Tool, Args: args}}
		}
	}
	return llm.NewFake(resps...)
}

type counting struct {
	inner llm.Client
	mu    sync.Mutex
	usage llm.Usage
}

func (c *counting) Chat(ctx context.Context, msgs []llm.Message, tools []llm.ToolSpec, opts llm.Options) (llm.Response, error) {
	resp, err := c.inner.Chat(ctx, msgs, tools, opts)
	c.mu.Lock()
	c.usage.InputTokens += resp.Usage.InputTokens
	c.usage.OutputTokens += resp.Usage.OutputTokens
	c.mu.Unlock()
	return resp, err
}

func Run(ctx context.Context, cases []Case, newAgent Factory) []Result {
	results := make([]Result, 0, len(cases))
	for _, c := range cases {
		results = append(results, runOne(ctx, c, newAgent))
	}
	return results
}

func runOne(ctx context.Context, c Case, newAgent Factory) Result {
	res := Result{Case: c}
	inst, err := newAgent(ctx, c)
	if err != nil {
		res.Failures = append(res.Failures, "setup: "+err.Error())
		return res
	}
	a := inst.Agent
	counter := &counting{inner: a.LLM}
	a.LLM = counter
	if l, ok := a.Learner.(*memory.Learner); ok {
		l.LLM = counter
	}
	var learnErr error
	a.OnError = func(err error) { learnErr = err }

	start := time.Now()
	answer, history, err := a.Run(ctx, nil, c.Input)
	res.Duration = time.Since(start)
	res.Answer = answer
	res.Usage = counter.usage
	for _, m := range history {
		if m.Role != llm.RoleAssistant {
			continue
		}
		res.Steps++
		for _, call := range m.ToolCalls {
			res.Tools = append(res.Tools, call.Name)
		}
	}
	if inst.Stored != nil {
		res.Stored = inst.Stored()
	}
	if err != nil {
		res.Failures = append(res.Failures, "run: "+err.Error())
		return res
	}
	if learnErr != nil {
		res.Failures = append(res.Failures, "learn: "+learnErr.Error())
	}
	res.Failures = append(res.Failures, check(c.Expect, res)...)
	return res
}

func anyContains(list []string, sub string) bool {
	sub = strings.ToLower(sub)
	for _, s := range list {
		if strings.Contains(strings.ToLower(s), sub) {
			return true
		}
	}
	return false
}

func check(e Expect, r Result) []string {
	var fails []string
	for _, want := range e.Tools {
		if !contains(r.Tools, want) {
			fails = append(fails, fmt.Sprintf("tool %q not called (called: %v)", want, r.Tools))
		}
	}
	if e.NoTools && len(r.Tools) > 0 {
		fails = append(fails, fmt.Sprintf("expected no tools, called %v", r.Tools))
	}
	lower := strings.ToLower(r.Answer)
	for _, sub := range e.AnswerContains {
		if !strings.Contains(lower, strings.ToLower(sub)) {
			fails = append(fails, fmt.Sprintf("answer missing %q", sub))
		}
	}
	if e.MaxSteps > 0 && r.Steps > e.MaxSteps {
		fails = append(fails, fmt.Sprintf("used %d steps, max %d", r.Steps, e.MaxSteps))
	}
	for _, sub := range e.StoredContains {
		if !anyContains(r.Stored, sub) {
			fails = append(fails, fmt.Sprintf("no stored fact contains %q (stored: %q)", sub, r.Stored))
		}
	}
	for _, sub := range e.StoredExcludes {
		if anyContains(r.Stored, sub) {
			fails = append(fails, fmt.Sprintf("stored fact contains forbidden %q (stored: %q)", sub, r.Stored))
		}
	}
	if e.StoredNone && len(r.Stored) > 0 {
		fails = append(fails, fmt.Sprintf("expected nothing stored, got %q", r.Stored))
	}
	return fails
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

func Report(results []Result) string {
	var b strings.Builder
	passed, steps, in, out := 0, 0, 0, 0
	for _, r := range results {
		mark := "PASS"
		if !r.Passed() {
			mark = "FAIL"
		} else {
			passed++
		}
		steps += r.Steps
		in += r.Usage.InputTokens
		out += r.Usage.OutputTokens
		fmt.Fprintf(&b, "%s  %-28s steps=%d tokens=%d/%d %s\n",
			mark, r.Case.Name, r.Steps, r.Usage.InputTokens, r.Usage.OutputTokens, r.Duration.Round(time.Millisecond))
		for _, f := range r.Failures {
			fmt.Fprintf(&b, "      - %s\n", f)
		}
	}
	n := len(results)
	if n == 0 {
		return "no cases\n"
	}
	fmt.Fprintf(&b, "\n%d/%d passed (%.0f%%), avg steps %.1f, tokens in/out %d/%d\n",
		passed, n, 100*float64(passed)/float64(n), float64(steps)/float64(n), in, out)
	return b.String()
}
