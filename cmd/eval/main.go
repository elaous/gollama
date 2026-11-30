package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/elaous/gollama/internal/agent"
	"github.com/elaous/gollama/internal/config"
	"github.com/elaous/gollama/internal/eval"
	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/memory"
	"github.com/elaous/gollama/internal/tools"
	"github.com/elaous/gollama/internal/vector"
)

func main() {
	casesPath := flag.String("cases", "evals/cases.json", "path to cases file")
	cfgPath := flag.String("config", "agent.json", "path to config file")
	live := flag.Bool("live", false, "use the real model instead of scripted responses")
	flag.Parse()

	if err := run(*casesPath, *cfgPath, *live); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(casesPath, cfgPath string, live bool) error {
	cfg, err := config.Load(cfgPath)
	if err != nil {
		return err
	}
	cases, err := eval.LoadCases(casesPath)
	if err != nil {
		return err
	}

	results := eval.Run(context.Background(), cases, factory(cfg, live))
	fmt.Print(eval.Report(results))
	for _, r := range results {
		if !r.Passed() {
			os.Exit(1)
		}
	}
	return nil
}

func factory(cfg config.Config, live bool) eval.Factory {
	return func(ctx context.Context, c eval.Case) (eval.Instance, error) {
		var client llm.Client = eval.FakeFromScript(c.Script)
		var embedder vector.Embedder = vector.HashEmbedder{}
		if live {
			client = llm.NewOllama(cfg.LLM.BaseURL, cfg.LLM.Model)
			embedder = vector.NewOllamaEmbedder(cfg.LLM.BaseURL, cfg.Memory.EmbedModel)
		}

		mem, err := memory.New(embedder, "", cfg.Memory.TopK, cfg.Memory.MinScore)
		if err != nil {
			return eval.Instance{}, err
		}
		mem.DedupeScore = cfg.Memory.DedupeScore
		for _, fact := range c.Setup {
			if err := mem.Remember(ctx, fact); err != nil {
				return eval.Instance{}, err
			}
		}

		builtins := []tools.Tool{tools.Clock(time.Now)}
		if !c.Extract {
			builtins = append(builtins, memory.Tool(mem))
		}
		reg := tools.NewRegistry()
		for _, t := range builtins {
			if err := reg.Register(t); err != nil {
				return eval.Instance{}, err
			}
		}
		opts := llm.Options{Temperature: cfg.LLM.Temperature, MaxTokens: cfg.LLM.MaxTokens}
		a := &agent.Agent{
			LLM:      client,
			Tools:    reg,
			Memory:   mem,
			System:   cfg.Agent.System,
			MaxSteps: cfg.Agent.MaxSteps,
			Opts:     opts,
		}
		if c.Extract {
			a.Learner = &memory.Learner{LLM: client, Mem: mem}
		}
		return eval.Instance{Agent: a, Stored: mem.Store.Texts}, nil
	}
}
