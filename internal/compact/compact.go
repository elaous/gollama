package compact

import (
	"context"
	"fmt"
	"strings"

	"github.com/elaous/gollama/internal/llm"
)

const summaryPrompt = `Summarize the conversation below for your own future reference.
Keep facts, decisions, names, numbers, and open tasks. Drop pleasantries.
Write under 200 words.`

const maxToolOutputChars = 500

type Compactor struct {
	LLM       llm.Client
	MaxTokens int
	KeepLast  int
	Opts      llm.Options
}

func EstimateTokens(msgs []llm.Message) int {
	chars := 0
	for _, m := range msgs {
		chars += len(m.Text) + 16
		for _, c := range m.ToolCalls {
			chars += len(c.Name) + len(c.Args)
		}
	}
	return chars / 4
}

func (c *Compactor) Compact(ctx context.Context, msgs []llm.Message) ([]llm.Message, bool, error) {
	if c.MaxTokens <= 0 || EstimateTokens(msgs) <= c.MaxTokens {
		return msgs, false, nil
	}
	cut := safeCut(msgs, c.KeepLast)
	if cut <= 0 {
		return msgs, false, nil
	}

	resp, err := c.LLM.Chat(ctx, []llm.Message{
		{Role: llm.RoleSystem, Text: summaryPrompt},
		{Role: llm.RoleUser, Text: render(msgs[:cut])},
	}, nil, c.Opts)
	if err != nil {
		return msgs, false, err
	}

	summary := llm.Message{Role: llm.RoleUser, Text: "Summary of the conversation so far:\n" + strings.TrimSpace(resp.Text)}
	out := make([]llm.Message, 0, 1+len(msgs)-cut)
	out = append(out, summary)
	out = append(out, msgs[cut:]...)
	return out, true, nil
}

func safeCut(msgs []llm.Message, keepLast int) int {
	if keepLast < 1 {
		keepLast = 1
	}
	cut := len(msgs) - keepLast
	for cut > 0 && msgs[cut].Role != llm.RoleUser {
		cut--
	}
	return cut
}

func render(msgs []llm.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		switch {
		case m.Role == llm.RoleTool:
			fmt.Fprintf(&b, "tool %s result: %s\n", m.ToolName, truncate(m.Text, maxToolOutputChars))
		case len(m.ToolCalls) > 0:
			for _, c := range m.ToolCalls {
				fmt.Fprintf(&b, "%s called %s(%s)\n", m.Role, c.Name, c.Args)
			}
			if m.Text != "" {
				fmt.Fprintf(&b, "%s: %s\n", m.Role, m.Text)
			}
		default:
			fmt.Fprintf(&b, "%s: %s\n", m.Role, m.Text)
		}
	}
	return b.String()
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
