package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strconv"
)

type LLM struct {
	Provider    string  `json:"provider"`
	BaseURL     string  `json:"base_url"`
	Model       string  `json:"model"`
	Temperature float64 `json:"temperature"`
	MaxTokens   int     `json:"max_tokens"`
	Stream      bool    `json:"stream"`
}

type Agent struct {
	System           string `json:"system"`
	MaxSteps         int    `json:"max_steps"`
	MaxContextTokens int    `json:"max_context_tokens"`
	KeepLast         int    `json:"keep_last"`
}

type Memory struct {
	Path        string  `json:"path"`
	TopK        int     `json:"top_k"`
	MinScore    float32 `json:"min_score"`
	EmbedModel  string  `json:"embed_model"`
	Extract     bool    `json:"extract"`
	DedupeScore float32 `json:"dedupe_score"`
}

type Config struct {
	LLM    LLM    `json:"llm"`
	Agent  Agent  `json:"agent"`
	Memory Memory `json:"memory"`
}

func Default() Config {
	return Config{
		LLM: LLM{
			Provider: "ollama",
			BaseURL:  "http://localhost:11434",
			Model:    "llama3.1",
			Stream:   true,
		},
		Agent: Agent{
			System:   "You are a concise assistant. Use tools when they help.",
			MaxSteps: 8,

			MaxContextTokens: 6000,
			KeepLast:         6,
		},
		Memory: Memory{
			Path: "memory.json", TopK: 3, MinScore: 0.4, EmbedModel: "nomic-embed-text",
			Extract: true, DedupeScore: 0.9,
		},
	}
}

func Load(path string) (Config, error) {
	cfg := Default()
	if path != "" {
		data, err := os.ReadFile(path)
		switch {
		case errors.Is(err, fs.ErrNotExist):
		case err != nil:
			return cfg, err
		default:
			if err := json.Unmarshal(data, &cfg); err != nil {
				return cfg, fmt.Errorf("parse %s: %w", path, err)
			}
		}
	}
	if err := applyEnv(&cfg); err != nil {
		return cfg, err
	}
	return cfg, cfg.Validate()
}

func applyEnv(cfg *Config) error {
	if v := os.Getenv("AGENT_MODEL"); v != "" {
		cfg.LLM.Model = v
	}
	if v := os.Getenv("AGENT_BASE_URL"); v != "" {
		cfg.LLM.BaseURL = v
	}
	if v := os.Getenv("AGENT_TEMPERATURE"); v != "" {
		t, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return fmt.Errorf("AGENT_TEMPERATURE: %w", err)
		}
		cfg.LLM.Temperature = t
	}
	return nil
}

func (c Config) Validate() error {
	switch {
	case c.LLM.Provider != "ollama":
		return fmt.Errorf("llm.provider %q not supported", c.LLM.Provider)
	case c.LLM.Model == "":
		return errors.New("llm.model is required")
	case c.LLM.Temperature < 0 || c.LLM.Temperature > 2:
		return fmt.Errorf("llm.temperature %v out of range [0,2]", c.LLM.Temperature)
	case c.Agent.MaxSteps < 1:
		return errors.New("agent.max_steps must be >= 1")
	case c.Agent.MaxContextTokens < 0 || (c.Agent.MaxContextTokens > 0 && c.Agent.KeepLast < 1):
		return errors.New("agent.keep_last must be >= 1 when max_context_tokens is set")
	case c.Memory.TopK < 1:
		return errors.New("memory.top_k must be >= 1")
	case c.Memory.DedupeScore < 0 || c.Memory.DedupeScore > 1:
		return fmt.Errorf("memory.dedupe_score %v out of range [0,1]", c.Memory.DedupeScore)
	}
	return nil
}
