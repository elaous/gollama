package vector

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"net/http"
	"strings"
	"unicode"
)

type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
}

type OllamaEmbedder struct {
	BaseURL string
	Model   string
	HTTP    *http.Client
}

func NewOllamaEmbedder(baseURL, model string) *OllamaEmbedder {
	return &OllamaEmbedder{BaseURL: strings.TrimRight(baseURL, "/"), Model: model, HTTP: http.DefaultClient}
}

func (o *OllamaEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	body, err := json.Marshal(map[string]any{"model": o.Model, "input": texts})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.BaseURL+"/api/embed", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := o.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return nil, err
	}
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama embed: status %d: %s", res.StatusCode, raw)
	}
	var out struct {
		Embeddings [][]float32 `json:"embeddings"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	if len(out.Embeddings) != len(texts) {
		return nil, fmt.Errorf("ollama embed: got %d vectors for %d texts", len(out.Embeddings), len(texts))
	}
	return out.Embeddings, nil
}

var accentFolder = strings.NewReplacer(
	"á", "a", "à", "a", "â", "a", "ã", "a", "é", "e", "ê", "e", "í", "i",
	"ó", "o", "ô", "o", "õ", "o", "ú", "u", "ü", "u", "ç", "c",
)

var stopwords = map[string]bool{
	"o": true, "os": true, "as": true, "um": true, "uma": true, "de": true, "da": true,
	"dos": true, "das": true, "em": true, "no": true, "na": true, "nos": true, "nas": true,
	"que": true, "e": true, "para": true, "por": true, "com": true, "meu": true, "minha": true,
	"qual": true, "quais": true, "como": true, "foi": true, "ser": true, "ao": true, "se": true,
	"a": true, "an": true, "the": true, "is": true, "are": true, "was": true, "my": true,
	"i": true, "me": true, "you": true, "your": true, "of": true, "on": true, "in": true,
	"to": true, "and": true, "what": true, "do": true, "does": true, "it": true,
}

type HashEmbedder struct {
	Dim int
}

func (h HashEmbedder) Embed(_ context.Context, texts []string) ([][]float32, error) {
	dim := h.Dim
	if dim <= 0 {
		dim = 256
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		v := make([]float32, dim)
		words := strings.FieldsFunc(accentFolder.Replace(strings.ToLower(text)), func(r rune) bool {
			return !unicode.IsLetter(r) && !unicode.IsDigit(r)
		})
		for _, w := range words {
			if stopwords[w] {
				continue
			}
			f := fnv.New32a()
			f.Write([]byte(w))
			v[int(f.Sum32())%dim]++
		}
		out[i] = normalized(v)
	}
	return out, nil
}

func normalized(v []float32) []float32 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return v
	}
	n := float32(math.Sqrt(sum))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x / n
	}
	return out
}
