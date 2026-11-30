package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/elaous/gollama/internal/llm"
)

type Tool interface {
	Spec() llm.ToolSpec
	Run(ctx context.Context, args json.RawMessage) (string, error)
}

type Registry struct {
	tools map[string]Tool
}

func NewRegistry() *Registry {
	return &Registry{tools: map[string]Tool{}}
}

func (r *Registry) Register(t Tool) error {
	name := t.Spec().Name
	if _, dup := r.tools[name]; dup {
		return fmt.Errorf("tool %q already registered", name)
	}
	r.tools[name] = t
	return nil
}

func (r *Registry) Specs() []llm.ToolSpec {
	specs := make([]llm.ToolSpec, 0, len(r.tools))
	for _, t := range r.tools {
		specs = append(specs, t.Spec())
	}
	sort.Slice(specs, func(i, j int) bool { return specs[i].Name < specs[j].Name })
	return specs
}

func (r *Registry) Run(ctx context.Context, call llm.ToolCall) (string, error) {
	t, ok := r.tools[call.Name]
	if !ok {
		return "", fmt.Errorf("unknown tool %q", call.Name)
	}
	return t.Run(ctx, call.Args)
}

type Func struct {
	Name        string
	Description string
	Schema      string
	Fn          func(ctx context.Context, args json.RawMessage) (string, error)
}

func (f Func) Spec() llm.ToolSpec {
	schema := f.Schema
	if schema == "" {
		schema = `{"type":"object","properties":{}}`
	}
	return llm.ToolSpec{Name: f.Name, Description: f.Description, Schema: json.RawMessage(schema)}
}

func (f Func) Run(ctx context.Context, args json.RawMessage) (string, error) {
	return f.Fn(ctx, args)
}
