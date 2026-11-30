package assistant

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
)

const memoryHeadroomMB = 768

type Model struct {
	ID         string
	Name       string
	URL        string
	Filename   string
	SizeMB     int64
	ContextLen int
	MinTotalMB int64
}

func (m *Model) NeededMB() int64 {
	return m.SizeMB*13/10 + memoryHeadroomMB
}

var chatModels = []Model{
	{
		ID: "gemma3-4b", Name: "Gemma 3 4B",
		URL:      "https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf",
		Filename: "gemma-3-4b-it-Q4_K_M.gguf", SizeMB: 2375, ContextLen: 4096, MinTotalMB: 6144,
	},
	{
		ID: "llama32-3b", Name: "Llama 3.2 3B",
		URL:      "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
		Filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf", SizeMB: 1926, ContextLen: 4096, MinTotalMB: 4096,
	},
	{
		ID: "qwen3-1.7b", Name: "Qwen3 1.7B",
		URL:      "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
		Filename: "Qwen3-1.7B-Q4_K_M.gguf", SizeMB: 1056, ContextLen: 2048, MinTotalMB: 3072,
	},
	{
		ID: "gemma3-1b", Name: "Gemma 3 1B",
		URL:      "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
		Filename: "gemma-3-1b-it-Q4_K_M.gguf", SizeMB: 769, ContextLen: 2048, MinTotalMB: 2048,
	},
}

var embedModel = Model{
	ID: "embeddinggemma-300m", Name: "EmbeddingGemma 300M",
	URL:      "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf",
	Filename: "embeddinggemma-300M-Q8_0.gguf", SizeMB: 318, ContextLen: 512, MinTotalMB: 6144,
}

type Memory struct {
	TotalMB int64
	AvailMB int64
}

var ErrNoModelFits = errors.New("assistant: no model fits this device's memory")

func CatalogSize() int { return len(chatModels) }

func CatalogAt(i int) *Model {
	if i < 0 || i >= len(chatModels) {
		return nil
	}
	m := chatModels[i]
	return &m
}

// Recommend picks the largest catalog model that fits both total and available memory.
func Recommend(totalMB, availMB int64) (*Model, error) {
	for i := range chatModels {
		m := chatModels[i]
		if totalMB >= m.MinTotalMB && availMB >= m.NeededMB() {
			return &m, nil
		}
	}
	return nil, ErrNoModelFits
}

// RecommendEmbedder returns the embedding model when memory allows it after the chat model, else nil.
func RecommendEmbedder(totalMB, availMB int64, chat *Model) *Model {
	if chat == nil || totalMB < embedModel.MinTotalMB || availMB < chat.NeededMB()+embedModel.NeededMB() {
		return nil
	}
	m := embedModel
	return &m
}

// ReadMemory reads /proc/meminfo; on Android the Kotlin side MAY pass ActivityManager values instead.
func ReadMemory() (*Memory, error) {
	return readMeminfo("/proc/meminfo")
}

func readMeminfo(path string) (*Memory, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var mem Memory
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		kb, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			mem.TotalMB = kb / 1024
		case "MemAvailable:":
			mem.AvailMB = kb / 1024
		}
	}
	if mem.TotalMB == 0 || mem.AvailMB == 0 {
		return nil, fmt.Errorf("assistant: cannot parse %s", path)
	}
	return &mem, sc.Err()
}
