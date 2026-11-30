package compact

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/elaous/gollama/internal/llm"
)

func pad(s string) string { return s + " " + strings.Repeat("x", 400) }

func turn(user, answer string) []llm.Message {
	return []llm.Message{
		{Role: llm.RoleUser, Text: pad(user)},
		{Role: llm.RoleAssistant, Text: pad(answer)},
	}
}

func TestUnderBudgetUntouchedAndNoModelCall(t *testing.T) {
	fake := llm.NewFake()
	c := &Compactor{LLM: fake, MaxTokens: 10000, KeepLast: 2}
	msgs := turn("hi", "hello")

	got, changed, err := c.Compact(context.Background(), msgs)
	if err != nil || changed || len(got) != 2 || len(fake.Calls) != 0 {
		t.Fatalf("changed=%v err=%v calls=%d", changed, err, len(fake.Calls))
	}
}

func TestSummarizesHeadKeepsTailFromUserMessage(t *testing.T) {
	var msgs []llm.Message
	msgs = append(msgs, turn("first question about Max", "first answer")...)
	msgs = append(msgs, turn("second question", "second answer")...)
	msgs = append(msgs, turn("third question", "third answer")...)

	fake := llm.NewFake(llm.Response{Text: "User asked about Max."})
	c := &Compactor{LLM: fake, MaxTokens: 100, KeepLast: 2}

	got, changed, err := c.Compact(context.Background(), msgs)
	if err != nil || !changed {
		t.Fatalf("changed=%v err=%v", changed, err)
	}
	if len(got) != 3 || !strings.Contains(got[0].Text, "User asked about Max.") {
		t.Fatalf("got %d msgs, first: %q", len(got), got[0].Text)
	}
	if got[1].Role != llm.RoleUser || !strings.Contains(got[1].Text, "third question") {
		t.Fatalf("tail must start at the last user turn: %+v", got[1])
	}
	if sent := fake.Calls[0][1].Text; !strings.Contains(sent, "first question about Max") || strings.Contains(sent, "third question") {
		t.Fatalf("wrong slice summarized: %q", sent[:80])
	}
}

func TestToolPairsNeverSplit(t *testing.T) {
	msgs := []llm.Message{
		{Role: llm.RoleUser, Text: pad("old")},
		{Role: llm.RoleAssistant, Text: pad("old answer")},
		{Role: llm.RoleUser, Text: pad("what time is it")},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "1", Name: "clock", Args: json.RawMessage(`{}`)}}},
		{Role: llm.RoleTool, ToolName: "clock", ToolCallID: "1", Text: "14:32"},
		{Role: llm.RoleAssistant, Text: "It is 14:32"},
	}
	fake := llm.NewFake(llm.Response{Text: "summary"})
	c := &Compactor{LLM: fake, MaxTokens: 50, KeepLast: 2}

	got, changed, err := c.Compact(context.Background(), msgs)
	if err != nil || !changed {
		t.Fatalf("changed=%v err=%v", changed, err)
	}
	if got[1].Role != llm.RoleUser || got[2].Role != llm.RoleAssistant || got[3].Role != llm.RoleTool {
		t.Fatalf("tool call/result pair broken: %+v", got)
	}
}

func TestSingleHugeTurnCannotBeCut(t *testing.T) {
	msgs := []llm.Message{
		{Role: llm.RoleUser, Text: pad("only turn")},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "1", Name: "read", Args: json.RawMessage(`{}`)}}},
		{Role: llm.RoleTool, ToolName: "read", Text: strings.Repeat("y", 4000)},
		{Role: llm.RoleAssistant, Text: "done"},
	}
	fake := llm.NewFake()
	c := &Compactor{LLM: fake, MaxTokens: 50, KeepLast: 2}

	got, changed, err := c.Compact(context.Background(), msgs)
	if err != nil || changed || len(got) != 4 || len(fake.Calls) != 0 {
		t.Fatalf("changed=%v err=%v calls=%d", changed, err, len(fake.Calls))
	}
}

func TestSummarizerErrorKeepsHistory(t *testing.T) {
	var msgs []llm.Message
	for range 3 {
		msgs = append(msgs, turn("q", "a")...)
	}
	c := &Compactor{LLM: llm.NewFake(), MaxTokens: 100, KeepLast: 2}
	got, changed, err := c.Compact(context.Background(), msgs)
	if err == nil || changed || len(got) != len(msgs) {
		t.Fatalf("changed=%v err=%v len=%d", changed, err, len(got))
	}
}

func TestToolOutputTruncatedInTranscript(t *testing.T) {
	out := render([]llm.Message{{Role: llm.RoleTool, ToolName: "read", Text: strings.Repeat("z", 2000)}})
	if len(out) > maxToolOutputChars+60 {
		t.Fatalf("transcript too long: %d", len(out))
	}
}
