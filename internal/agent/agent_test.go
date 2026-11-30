package agent

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/elaous/gollama/internal/compact"
	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/memory"
	"github.com/elaous/gollama/internal/tools"
	"github.com/elaous/gollama/internal/vector"
)

func newRegistry(t *testing.T) *tools.Registry {
	t.Helper()
	reg := tools.NewRegistry()
	fixed := func() time.Time { return time.Date(2026, 11, 30, 14, 32, 0, 0, time.UTC) }
	if err := reg.Register(tools.Clock(fixed)); err != nil {
		t.Fatal(err)
	}
	return reg
}

func clockCall() llm.ToolCall {
	return llm.ToolCall{ID: "c1", Name: "clock", Args: json.RawMessage(`{}`)}
}

func TestRunToolThenAnswer(t *testing.T) {
	fake := llm.NewFake(
		llm.Response{ToolCalls: []llm.ToolCall{clockCall()}},
		llm.Response{Text: "It's 14:32."},
	)
	a := &Agent{LLM: fake, Tools: newRegistry(t), System: "be brief"}

	got, hist, err := a.Run(context.Background(), nil, "what time is now?")
	if err != nil {
		t.Fatal(err)
	}
	if got != "It's 14:32." {
		t.Fatalf("answer = %q", got)
	}
	if len(hist) != 4 {
		t.Fatalf("history len = %d, want 4", len(hist))
	}
	second := fake.Calls[1]
	last := second[len(second)-1]
	if last.Role != llm.RoleTool || !strings.Contains(last.Text, "2026-11-30T14:32:00Z") {
		t.Fatalf("tool result not fed back: %+v", last)
	}
	if second[0].Role != llm.RoleSystem {
		t.Fatalf("system prompt missing: %+v", second[0])
	}
}

func TestUnknownToolErrorReachesModel(t *testing.T) {
	fake := llm.NewFake(
		llm.Response{ToolCalls: []llm.ToolCall{{ID: "x", Name: "nope", Args: json.RawMessage(`{}`)}}},
		llm.Response{Text: "sorry"},
	)
	a := &Agent{LLM: fake, Tools: newRegistry(t)}

	if _, _, err := a.Run(context.Background(), nil, "hi"); err != nil {
		t.Fatal(err)
	}
	second := fake.Calls[1]
	if got := second[len(second)-1].Text; !strings.HasPrefix(got, "error: unknown tool") {
		t.Fatalf("tool message = %q", got)
	}
}

func TestRecalledMemoryReachesSystemPrompt(t *testing.T) {
	ctx := context.Background()
	mem, err := memory.New(vector.HashEmbedder{}, "", 2, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if err := mem.Remember(ctx, "my dog is named Max"); err != nil {
		t.Fatal(err)
	}
	if err := mem.Remember(ctx, "invoice is due on friday"); err != nil {
		t.Fatal(err)
	}

	fake := llm.NewFake(llm.Response{Text: "Max"})
	a := &Agent{LLM: fake, Tools: newRegistry(t), Memory: mem, System: "be brief"}
	if _, _, err := a.Run(ctx, nil, "what is my dog called?"); err != nil {
		t.Fatal(err)
	}

	sys := fake.Calls[0][0]
	if sys.Role != llm.RoleSystem || !strings.Contains(sys.Text, "my dog is named Max") {
		t.Fatalf("memory missing from system prompt: %q", sys.Text)
	}
	if strings.Contains(sys.Text, "invoice") {
		t.Fatalf("irrelevant memory injected: %q", sys.Text)
	}
}

func TestOnTokenStreamsFinalAnswer(t *testing.T) {
	var got []string
	a := &Agent{
		LLM:     llm.NewFake(llm.Response{Text: "Hello brave world"}),
		Tools:   newRegistry(t),
		OnToken: func(s string) { got = append(got, s) },
	}
	answer, _, err := a.Run(context.Background(), nil, "hi")
	if err != nil || answer != "Hello brave world" {
		t.Fatalf("answer=%q err=%v", answer, err)
	}
	if strings.Join(got, "") != "Hello brave world" || len(got) != 3 {
		t.Fatalf("tokens = %q", got)
	}
}

func TestCompactionShrinksHistoryBeforeCall(t *testing.T) {
	long := strings.Repeat("word ", 200)
	var history []llm.Message
	for range 3 {
		history = append(history,
			llm.Message{Role: llm.RoleUser, Text: long},
			llm.Message{Role: llm.RoleAssistant, Text: long},
		)
	}
	fake := llm.NewFake(llm.Response{Text: "earlier: user chatted"}, llm.Response{Text: "final answer"})
	a := &Agent{
		LLM:       fake,
		Tools:     newRegistry(t),
		Compactor: &compact.Compactor{LLM: fake, MaxTokens: 300, KeepLast: 2},
	}

	got, newHistory, err := a.Run(context.Background(), history, "next question")
	if err != nil || got != "final answer" {
		t.Fatalf("got=%q err=%v", got, err)
	}
	if len(fake.Calls) != 2 {
		t.Fatalf("calls = %d, want summary + answer", len(fake.Calls))
	}
	answerCall := fake.Calls[1]
	if !strings.Contains(answerCall[0].Text, "earlier: user chatted") {
		t.Fatalf("summary missing from answer prompt: %+v", answerCall[0])
	}
	if len(newHistory) >= len(history)+2 {
		t.Fatalf("history not shrunk: %d", len(newHistory))
	}
}

type stubLearner struct {
	user, assistant string
	err             error
}

func (s *stubLearner) Learn(_ context.Context, user, assistant string) error {
	s.user, s.assistant = user, assistant
	return s.err
}

func TestLearnerSeesFinalExchangeAndErrorsDoNotFailTurn(t *testing.T) {
	stub := &stubLearner{err: errors.New("extractor down")}
	var reported error
	a := &Agent{
		LLM:     llm.NewFake(llm.Response{Text: "Hello!"}),
		Tools:   newRegistry(t),
		Learner: stub,
		OnError: func(err error) { reported = err },
	}

	got, _, err := a.Run(context.Background(), nil, "my name is Sam")
	if err != nil || got != "Hello!" {
		t.Fatalf("got=%q err=%v", got, err)
	}
	if stub.user != "my name is Sam" || stub.assistant != "Hello!" {
		t.Fatalf("learner saw %q / %q", stub.user, stub.assistant)
	}
	if reported == nil {
		t.Fatal("learn error was not reported")
	}
}

func TestMaxSteps(t *testing.T) {
	loop := llm.Response{ToolCalls: []llm.ToolCall{clockCall()}}
	fake := llm.NewFake(loop, loop, loop)
	a := &Agent{LLM: fake, Tools: newRegistry(t), MaxSteps: 3}

	_, _, err := a.Run(context.Background(), nil, "loop forever")
	if !errors.Is(err, ErrMaxSteps) {
		t.Fatalf("err = %v, want ErrMaxSteps", err)
	}
}
