package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/tools"
)

var ErrMaxSteps = errors.New("agent: max steps reached without a final answer")

type Recaller interface {
	Recall(ctx context.Context, query string) ([]string, error)
}

type Compactor interface {
	Compact(ctx context.Context, msgs []llm.Message) ([]llm.Message, bool, error)
}

type Learner interface {
	Learn(ctx context.Context, user, assistant string) error
}

type Agent struct {
	LLM           llm.Client
	Tools         *tools.Registry
	Memory        Recaller
	Learner       Learner
	Compactor     Compactor
	OnError       func(error)
	OnToken       func(string)
	System        string
	RecallHeading string
	Opts          llm.Options
	MaxSteps      int
}

func (a *Agent) Run(ctx context.Context, history []llm.Message, input string) (string, []llm.Message, error) {
	history = append(history, llm.Message{Role: llm.RoleUser, Text: input})
	maxSteps := a.MaxSteps
	if maxSteps <= 0 {
		maxSteps = 8
	}
	specs := a.Tools.Specs()

	system := a.System
	if a.Memory != nil {
		facts, err := a.Memory.Recall(ctx, input)
		if err != nil {
			return "", history, err
		}
		if len(facts) > 0 {
			heading := a.RecallHeading
			if heading == "" {
				heading = "Relevant memories"
			}
			system += "\n\n" + heading + ":\n- " + strings.Join(facts, "\n- ")
		}
	}

	for range maxSteps {
		history = a.compact(ctx, history)
		msgs := history
		if system != "" {
			msgs = append([]llm.Message{{Role: llm.RoleSystem, Text: system}}, history...)
		}
		resp, err := a.chat(ctx, msgs, specs)
		if err != nil {
			return "", history, err
		}
		history = append(history, llm.Message{Role: llm.RoleAssistant, Text: resp.Text, ToolCalls: resp.ToolCalls})
		if len(resp.ToolCalls) == 0 {
			a.learn(ctx, input, resp.Text)
			return resp.Text, history, nil
		}
		for _, call := range resp.ToolCalls {
			out, err := a.Tools.Run(ctx, call)
			if err != nil {
				out = fmt.Sprintf("error: %v", err)
			}
			history = append(history, llm.Message{Role: llm.RoleTool, Text: out, ToolCallID: call.ID, ToolName: call.Name})
		}
	}
	return "", history, ErrMaxSteps
}

func (a *Agent) compact(ctx context.Context, history []llm.Message) []llm.Message {
	if a.Compactor == nil {
		return history
	}
	out, _, err := a.Compactor.Compact(ctx, history)
	if err != nil {
		if a.OnError != nil {
			a.OnError(err)
		}
		return history
	}
	return out
}

func (a *Agent) chat(ctx context.Context, msgs []llm.Message, specs []llm.ToolSpec) (llm.Response, error) {
	if s, ok := a.LLM.(llm.Streamer); ok && a.OnToken != nil {
		return s.ChatStream(ctx, msgs, specs, a.Opts, a.OnToken)
	}
	return a.LLM.Chat(ctx, msgs, specs, a.Opts)
}

func (a *Agent) learn(ctx context.Context, user, assistant string) {
	if a.Learner == nil {
		return
	}
	if err := a.Learner.Learn(ctx, user, assistant); err != nil && a.OnError != nil {
		a.OnError(err)
	}
}
