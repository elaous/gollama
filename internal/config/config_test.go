package config

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestMissingFileGivesDefaults(t *testing.T) {
	cfg, err := Load(filepath.Join(t.TempDir(), "absent.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(cfg, Default()) {
		t.Fatalf("got %+v", cfg)
	}
}

func TestFileOverridesOnlyGivenFields(t *testing.T) {
	path := filepath.Join(t.TempDir(), "agent.json")
	if err := os.WriteFile(path, []byte(`{"llm":{"model":"qwen3"},"agent":{"max_steps":3}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("AGENT_MODEL", "")
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.LLM.Model != "qwen3" || cfg.Agent.MaxSteps != 3 {
		t.Fatalf("override missing: %+v", cfg)
	}
	if cfg.LLM.BaseURL != Default().LLM.BaseURL || cfg.Memory.TopK != 3 {
		t.Fatalf("defaults lost: %+v", cfg)
	}
}

func TestEnvBeatsFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "agent.json")
	if err := os.WriteFile(path, []byte(`{"llm":{"model":"qwen3"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("AGENT_MODEL", "mistral")
	t.Setenv("AGENT_TEMPERATURE", "0.7")
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.LLM.Model != "mistral" || cfg.LLM.Temperature != 0.7 {
		t.Fatalf("env not applied: %+v", cfg.LLM)
	}
}

func TestValidation(t *testing.T) {
	t.Setenv("AGENT_MODEL", "")
	t.Setenv("AGENT_TEMPERATURE", "5")
	if _, err := Load(""); err == nil {
		t.Fatal("want temperature range error")
	}
}
