package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/elaous/gollama/internal/agent"
	"github.com/elaous/gollama/internal/compact"
	"github.com/elaous/gollama/internal/config"
	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/memory"
	"github.com/elaous/gollama/internal/tools"
	"github.com/elaous/gollama/internal/vector"
)

func main() {
	cfgPath := flag.String("config", "agent.json", "path to config file")
	flag.Parse()

	if err := run(*cfgPath); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(cfgPath string) error {
	cfg, err := config.Load(cfgPath)
	if err != nil {
		return err
	}
	ctx := context.Background()

	mem, err := memory.New(
		vector.NewOllamaEmbedder(cfg.LLM.BaseURL, cfg.Memory.EmbedModel),
		cfg.Memory.Path, cfg.Memory.TopK, cfg.Memory.MinScore,
	)
	if err != nil {
		return err
	}
	mem.DedupeScore = cfg.Memory.DedupeScore

	reg := tools.NewRegistry()
	builtins := []tools.Tool{tools.Clock(time.Now)}
	if !cfg.Memory.Extract {
		builtins = append(builtins, memory.Tool(mem))
	}
	for _, t := range builtins {
		if err := reg.Register(t); err != nil {
			return err
		}
	}

	client := llm.NewOllama(cfg.LLM.BaseURL, cfg.LLM.Model)
	opts := llm.Options{Temperature: cfg.LLM.Temperature, MaxTokens: cfg.LLM.MaxTokens}
	a := &agent.Agent{
		LLM:      client,
		Tools:    reg,
		Memory:   mem,
		System:   cfg.Agent.System,
		MaxSteps: cfg.Agent.MaxSteps,
		Opts:     opts,
		OnError:  func(err error) { fmt.Fprintln(os.Stderr, "memory:", err) },
	}
	if cfg.Memory.Extract {
		a.Learner = &memory.Learner{LLM: client, Mem: mem}
	}
	if cfg.Agent.MaxContextTokens > 0 {
		a.Compactor = &compact.Compactor{
			LLM: client, MaxTokens: cfg.Agent.MaxContextTokens, KeepLast: cfg.Agent.KeepLast, Opts: opts,
		}
	}
	streamed := false
	if cfg.LLM.Stream {
		a.OnToken = func(s string) {
			streamed = true
			fmt.Print(s)
		}
	}

	var history []llm.Message
	in := bufio.NewScanner(os.Stdin)
	fmt.Print("> ")
	for in.Scan() {
		streamed = false
		answer, h, err := a.Run(ctx, history, in.Text())
		switch {
		case err != nil:
			fmt.Fprintln(os.Stderr, "\nerror:", err)
		case streamed:
			history = h
			fmt.Println()
		default:
			history = h
			fmt.Println(answer)
		}
		fmt.Print("> ")
	}
	return in.Err()
}
