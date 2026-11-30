package vector

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"sort"
	"sync"
)

type Item struct {
	Text string    `json:"text"`
	Vec  []float32 `json:"vec"`
}

type Hit struct {
	Index int
	Text  string
	Score float32
}

type Store struct {
	mu    sync.RWMutex
	items []Item
}

func NewStore() *Store {
	return &Store{}
}

func (s *Store) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.items)
}

func (s *Store) Texts() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]string, len(s.items))
	for i, it := range s.items {
		out[i] = it.Text
	}
	return out
}

func (s *Store) Add(text string, vec []float32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.checkDim(len(vec)); err != nil {
		return err
	}
	s.items = append(s.items, Item{Text: text, Vec: normalized(vec)})
	return nil
}

func (s *Store) Replace(index int, text string, vec []float32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if index < 0 || index >= len(s.items) {
		return fmt.Errorf("vector: index %d out of range", index)
	}
	if len(vec) != len(s.items[index].Vec) {
		return fmt.Errorf("vector: dimension %d, store has %d", len(vec), len(s.items[index].Vec))
	}
	s.items[index] = Item{Text: text, Vec: normalized(vec)}
	return nil
}

func (s *Store) Search(query []float32, k int) ([]Hit, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.items) == 0 {
		return nil, nil
	}
	if err := s.checkDim(len(query)); err != nil {
		return nil, err
	}
	q := normalized(query)
	hits := make([]Hit, len(s.items))
	for i, it := range s.items {
		hits[i] = Hit{Index: i, Text: it.Text, Score: dot(q, it.Vec)}
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if k > 0 && k < len(hits) {
		hits = hits[:k]
	}
	return hits, nil
}

func (s *Store) Save(path string) error {
	s.mu.RLock()
	data, err := json.Marshal(s.items)
	s.mu.RUnlock()
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func (s *Store) Load(path string) error {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var items []Item
	if err := json.Unmarshal(data, &items); err != nil {
		return fmt.Errorf("parse %s: %w", path, err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.items = items
	return nil
}

func (s *Store) checkDim(n int) error {
	if n == 0 {
		return errors.New("vector: empty vector")
	}
	if len(s.items) > 0 && len(s.items[0].Vec) != n {
		return fmt.Errorf("vector: dimension %d, store has %d", n, len(s.items[0].Vec))
	}
	return nil
}

func dot(a, b []float32) float32 {
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}
