package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

type Ollama struct {
	BaseURL string
	Model   string
	HTTP    *http.Client
}

func NewOllama(baseURL, model string) *Ollama {
	return &Ollama{BaseURL: strings.TrimRight(baseURL, "/"), Model: model, HTTP: http.DefaultClient}
}

type ollamaFunction struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type ollamaToolCall struct {
	Function ollamaFunction `json:"function"`
}

type ollamaMessage struct {
	Role      string           `json:"role"`
	Content   string           `json:"content"`
	ToolCalls []ollamaToolCall `json:"tool_calls,omitempty"`
	ToolName  string           `json:"tool_name,omitempty"`
}

type ollamaTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
}

type ollamaRequest struct {
	Model    string          `json:"model"`
	Messages []ollamaMessage `json:"messages"`
	Tools    []ollamaTool    `json:"tools,omitempty"`
	Stream   bool            `json:"stream"`
	Options  map[string]any  `json:"options,omitempty"`
}

type ollamaResponse struct {
	Message         ollamaMessage `json:"message"`
	PromptEvalCount int           `json:"prompt_eval_count"`
	EvalCount       int           `json:"eval_count"`
	Error           string        `json:"error"`
}

func (o *Ollama) Chat(ctx context.Context, msgs []Message, tools []ToolSpec, opts Options) (Response, error) {
	body, err := json.Marshal(o.buildRequest(msgs, tools, opts))
	if err != nil {
		return Response{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.BaseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return Response{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := o.HTTP.Do(req)
	if err != nil {
		return Response{}, err
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return Response{}, err
	}
	if res.StatusCode != http.StatusOK {
		return Response{}, fmt.Errorf("ollama: status %d: %s", res.StatusCode, raw)
	}
	var out ollamaResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return Response{}, err
	}
	if out.Error != "" {
		return Response{}, fmt.Errorf("ollama: %s", out.Error)
	}
	return parseOllama(out), nil
}

func (o *Ollama) ChatStream(ctx context.Context, msgs []Message, tools []ToolSpec, opts Options, onToken func(string)) (Response, error) {
	payload := o.buildRequest(msgs, tools, opts)
	payload.Stream = true
	body, err := json.Marshal(payload)
	if err != nil {
		return Response{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.BaseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return Response{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := o.HTTP.Do(req)
	if err != nil {
		return Response{}, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(res.Body)
		return Response{}, fmt.Errorf("ollama: status %d: %s", res.StatusCode, raw)
	}

	var acc ollamaResponse
	dec := json.NewDecoder(res.Body)
	for {
		var chunk ollamaResponse
		if err := dec.Decode(&chunk); err == io.EOF {
			break
		} else if err != nil {
			return Response{}, err
		}
		if chunk.Error != "" {
			return Response{}, fmt.Errorf("ollama: %s", chunk.Error)
		}
		if chunk.Message.Content != "" {
			acc.Message.Content += chunk.Message.Content
			if onToken != nil {
				onToken(chunk.Message.Content)
			}
		}
		acc.Message.ToolCalls = append(acc.Message.ToolCalls, chunk.Message.ToolCalls...)
		if chunk.PromptEvalCount > 0 {
			acc.PromptEvalCount = chunk.PromptEvalCount
		}
		if chunk.EvalCount > 0 {
			acc.EvalCount = chunk.EvalCount
		}
	}
	return parseOllama(acc), nil
}

func (o *Ollama) buildRequest(msgs []Message, tools []ToolSpec, opts Options) ollamaRequest {
	req := ollamaRequest{Model: o.Model, Stream: false, Options: map[string]any{"temperature": opts.Temperature}}
	if opts.MaxTokens > 0 {
		req.Options["num_predict"] = opts.MaxTokens
	}
	for _, m := range msgs {
		om := ollamaMessage{Role: string(m.Role), Content: m.Text, ToolName: m.ToolName}
		for _, c := range m.ToolCalls {
			om.ToolCalls = append(om.ToolCalls, ollamaToolCall{Function: ollamaFunction{Name: c.Name, Arguments: c.Args}})
		}
		req.Messages = append(req.Messages, om)
	}
	for _, t := range tools {
		var ot ollamaTool
		ot.Type = "function"
		ot.Function.Name = t.Name
		ot.Function.Description = t.Description
		ot.Function.Parameters = t.Schema
		req.Tools = append(req.Tools, ot)
	}
	return req
}

func parseOllama(out ollamaResponse) Response {
	r := Response{
		Text:  out.Message.Content,
		Stop:  StopEnd,
		Usage: Usage{InputTokens: out.PromptEvalCount, OutputTokens: out.EvalCount},
	}
	for i, c := range out.Message.ToolCalls {
		r.ToolCalls = append(r.ToolCalls, ToolCall{
			ID:   fmt.Sprintf("call_%d", i),
			Name: c.Function.Name,
			Args: c.Function.Arguments,
		})
	}
	if len(r.ToolCalls) > 0 {
		r.Stop = StopToolUse
	}
	return r
}
