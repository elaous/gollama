package llm

import (
	"context"
	"encoding/json"
)

type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

const (
	StopEnd     = "end_turn"
	StopToolUse = "tool_use"
	StopLength  = "length"
)

type ToolCall struct {
	ID   string          `json:"id"`
	Name string          `json:"name"`
	Args json.RawMessage `json:"args"`
}

type Message struct {
	Role       Role       `json:"role"`
	Text       string     `json:"text,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	ToolName   string     `json:"tool_name,omitempty"`
}

type ToolSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Schema      json.RawMessage `json:"schema"`
}

type Usage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

type Response struct {
	Text      string
	ToolCalls []ToolCall
	Stop      string
	Usage     Usage
}

type Options struct {
	Temperature float64
	MaxTokens   int
}

type Client interface {
	Chat(ctx context.Context, msgs []Message, tools []ToolSpec, opts Options) (Response, error)
}

type Streamer interface {
	ChatStream(ctx context.Context, msgs []Message, tools []ToolSpec, opts Options, onToken func(string)) (Response, error)
}
