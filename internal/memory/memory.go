package memory

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/elaous/gollama/internal/tools"
	"github.com/elaous/gollama/internal/vector"
)

type Memory struct {
	Embedder vector.Embedder
	Store    *vector.Store
	TopK     int
	MinScore float32
	Path     string

	DedupeScore float32
}

func New(e vector.Embedder, path string, topK int, minScore float32) (*Memory, error) {
	m := &Memory{Embedder: e, Store: vector.NewStore(), TopK: topK, MinScore: minScore, Path: path}
	if path != "" {
		if err := m.Store.Load(path); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func (m *Memory) Remember(ctx context.Context, text string) error {
	vecs, err := m.Embedder.Embed(ctx, []string{text})
	if err != nil {
		return err
	}
	if err := m.addOrReplace(text, vecs[0]); err != nil {
		return err
	}
	if m.Path == "" {
		return nil
	}
	return m.Store.Save(m.Path)
}

func (m *Memory) addOrReplace(text string, vec []float32) error {
	if m.DedupeScore > 0 && m.Store.Len() > 0 {
		hits, err := m.Store.Search(vec, 1)
		if err != nil {
			return err
		}
		if len(hits) > 0 && hits[0].Score >= m.DedupeScore {
			return m.Store.Replace(hits[0].Index, text, vec)
		}
	}
	return m.Store.Add(text, vec)
}

func (m *Memory) Recall(ctx context.Context, query string) ([]string, error) {
	if m.Store.Len() == 0 {
		return nil, nil
	}
	vecs, err := m.Embedder.Embed(ctx, []string{query})
	if err != nil {
		return nil, err
	}
	hits, err := m.Store.Search(vecs[0], m.TopK)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, h := range hits {
		if h.Score >= m.MinScore {
			out = append(out, h.Text)
		}
	}
	return out, nil
}

func Tool(m *Memory) tools.Tool {
	return tools.Func{
		Name:        "remember",
		Description: "Saves a fact about the user or their world for future conversations.",
		Schema:      `{"type":"object","properties":{"text":{"type":"string","description":"The fact to save, as a short sentence."}},"required":["text"]}`,
		Fn: func(ctx context.Context, args json.RawMessage) (string, error) {
			var in struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(args, &in); err != nil {
				return "", err
			}
			if in.Text == "" {
				return "", errors.New("text is required")
			}
			if err := m.Remember(ctx, in.Text); err != nil {
				return "", err
			}
			return "saved", nil
		},
	}
}
