package records

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"
	"sync"

	"github.com/elaous/gollama/internal/vector"
)

const maxChunkChars = 800

type Document struct {
	ID     string      `json:"id"`
	Title  string      `json:"title"`
	Date   string      `json:"date"`
	Chunks []string    `json:"chunks"`
	Vecs   [][]float32 `json:"vecs"`
}

type Store struct {
	Embedder vector.Embedder
	TopK     int
	MinScore float32
	Path     string

	mu    sync.Mutex
	docs  []Document
	index *vector.Store
	owner []int
}

func New(e vector.Embedder, path string, topK int, minScore float32) (*Store, error) {
	s := &Store{Embedder: e, TopK: topK, MinScore: minScore, Path: path, index: vector.NewStore()}
	if path == "" {
		return s, nil
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(data, &s.docs); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	return s, s.rebuild()
}

func (s *Store) Add(ctx context.Context, id, title, date, text string) error {
	if id == "" {
		return errors.New("records: id is required")
	}
	chunks := Chunk(text)
	if len(chunks) == 0 {
		return errors.New("records: empty text")
	}
	vecs, err := s.Embedder.Embed(ctx, chunks)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	doc := Document{ID: id, Title: title, Date: date, Chunks: chunks, Vecs: vecs}
	replaced := false
	for i := range s.docs {
		if s.docs[i].ID == id {
			s.docs[i] = doc
			replaced = true
		}
	}
	if !replaced {
		s.docs = append(s.docs, doc)
	}
	return s.commit()
}

func (s *Store) Remove(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	kept := s.docs[:0]
	for _, d := range s.docs {
		if d.ID != id {
			kept = append(kept, d)
		}
	}
	s.docs = kept
	return s.commit()
}

func (s *Store) IDs() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	ids := make([]string, len(s.docs))
	for i, d := range s.docs {
		ids[i] = d.ID
	}
	return ids
}

func (s *Store) Recall(ctx context.Context, query string) ([]string, error) {
	s.mu.Lock()
	empty := len(s.docs) == 0
	s.mu.Unlock()
	if empty {
		return nil, nil
	}
	vecs, err := s.Embedder.Embed(ctx, []string{query})
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	hits, err := s.index.Search(vecs[0], s.TopK)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, h := range hits {
		if h.Score < s.MinScore {
			continue
		}
		d := s.docs[s.owner[h.Index]]
		out = append(out, fmt.Sprintf("[%s, %s] %s", d.Title, d.Date, h.Text))
	}
	return out, nil
}

func (s *Store) commit() error {
	if err := s.rebuild(); err != nil {
		return err
	}
	if s.Path == "" {
		return nil
	}
	data, err := json.Marshal(s.docs)
	if err != nil {
		return err
	}
	tmp := s.Path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.Path)
}

func (s *Store) rebuild() error {
	s.index = vector.NewStore()
	s.owner = s.owner[:0]
	for di, d := range s.docs {
		for ci, c := range d.Chunks {
			if err := s.index.Add(c, d.Vecs[ci]); err != nil {
				return err
			}
			s.owner = append(s.owner, di)
		}
	}
	return nil
}

func Chunk(text string) []string {
	var chunks []string
	var cur strings.Builder
	flush := func() {
		if t := strings.TrimSpace(cur.String()); t != "" {
			chunks = append(chunks, t)
		}
		cur.Reset()
	}
	for _, para := range strings.Split(text, "\n\n") {
		para = strings.TrimSpace(para)
		for len([]rune(para)) > maxChunkChars {
			r := []rune(para)
			cut := maxChunkChars
			if i := strings.LastIndex(string(r[:cut]), ". "); i > 0 {
				cut = len([]rune(string(r[:cut])[:i+1]))
			}
			flush()
			cur.WriteString(string(r[:cut]))
			flush()
			para = strings.TrimSpace(string(r[cut:]))
		}
		if cur.Len()+len(para) > maxChunkChars {
			flush()
		}
		if cur.Len() > 0 {
			cur.WriteString("\n")
		}
		cur.WriteString(para)
	}
	flush()
	return chunks
}
