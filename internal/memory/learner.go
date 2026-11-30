package memory

import (
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/elaous/gollama/internal/llm"
)

const extractPrompt = `You extract long-term memories from one conversation turn.
Return a JSON array of short strings, one durable fact each, or [] if there is none.
Rules:
- Only facts the user stated about themselves, their people, projects, or preferences.
- Skip the assistant's own suggestions, one-off task details, and small talk.
- Never include secrets, passwords, ID numbers, or payment card numbers.
- Write each fact as a standalone sentence.
Output only the JSON array.`

const maxFactsPerTurn = 5

type Learner struct {
	LLM  llm.Client
	Mem  *Memory
	Opts llm.Options
}

func (l *Learner) Learn(ctx context.Context, user, assistant string) error {
	msgs := []llm.Message{
		{Role: llm.RoleSystem, Text: extractPrompt},
		{Role: llm.RoleUser, Text: "User said:\n" + user + "\n\nAssistant replied:\n" + assistant},
	}
	resp, err := l.LLM.Chat(ctx, msgs, nil, l.Opts)
	if err != nil {
		return err
	}
	facts, err := parseFacts(resp.Text)
	if err != nil {
		return err
	}
	for _, f := range facts {
		if err := l.Mem.Remember(ctx, f); err != nil {
			return err
		}
	}
	return nil
}

func parseFacts(s string) ([]string, error) {
	start, end := strings.Index(s, "["), strings.LastIndex(s, "]")
	if start < 0 || end < start {
		return nil, errors.New("extractor: no JSON array in reply")
	}
	var raw []string
	if err := json.Unmarshal([]byte(s[start:end+1]), &raw); err != nil {
		return nil, err
	}
	var facts []string
	for _, f := range raw {
		if f = strings.TrimSpace(f); f != "" {
			facts = append(facts, f)
		}
		if len(facts) == maxFactsPerTurn {
			break
		}
	}
	return facts, nil
}
