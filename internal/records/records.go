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
	"time"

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
	var docs []Document
	if err := json.Unmarshal(data, &docs); err != nil {
		if mvErr := os.Rename(path, fmt.Sprintf("%s.corrupt-%d", path, time.Now().Unix())); mvErr != nil {
			return nil, fmt.Errorf("parse %s: %w", path, err)
		}
		return s, nil
	}
	docs = withChunks(docs)
	if err := s.install(docs); err != nil || s.dimMismatch(context.Background()) {
		docs, err = s.reembed(context.Background(), docs)
		if err != nil {
			return nil, err
		}
		if err := s.install(docs); err != nil {
			return nil, err
		}
		return s, s.save(docs)
	}
	return s, nil
}

func withChunks(docs []Document) []Document {
	kept := docs[:0]
	for _, d := range docs {
		if len(d.Chunks) > 0 {
			kept = append(kept, d)
		}
	}
	return kept
}

func (s *Store) dimMismatch(ctx context.Context) bool {
	if len(s.docs) == 0 {
		return false
	}
	probe, err := s.Embedder.Embed(ctx, []string{"probe"})
	return err != nil || len(probe) != 1 || len(probe[0]) != len(s.docs[0].Vecs[0])
}

func (s *Store) reembed(ctx context.Context, docs []Document) ([]Document, error) {
	out := make([]Document, len(docs))
	for i, d := range docs {
		vecs, err := s.Embedder.Embed(ctx, d.Chunks)
		if err != nil {
			return nil, err
		}
		d.Vecs = vecs
		out[i] = d
	}
	return out, nil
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
	docs := make([]Document, 0, len(s.docs)+1)
	replaced := false
	for _, d := range s.docs {
		if d.ID == id {
			d = doc
			replaced = true
		}
		docs = append(docs, d)
	}
	if !replaced {
		docs = append(docs, doc)
	}
	return s.commit(docs)
}

func (s *Store) Remove(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	kept := make([]Document, 0, len(s.docs))
	for _, d := range s.docs {
		if d.ID != id {
			kept = append(kept, d)
		}
	}
	return s.commit(kept)
}

func (s *Store) Overview(maxDocs int) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []string
	for i := len(s.docs) - 1; i >= 0 && len(out) < maxDocs; i-- {
		d := s.docs[i]
		out = append(out, fmt.Sprintf("[%s, %s] %s", d.Title, d.Date, d.Chunks[0]))
	}
	return out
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

func (s *Store) commit(docs []Document) error {
	oldDocs, oldIndex, oldOwner := s.docs, s.index, s.owner
	if err := s.install(docs); err != nil {
		return err
	}
	if err := s.save(docs); err != nil {
		s.docs, s.index, s.owner = oldDocs, oldIndex, oldOwner
		return err
	}
	return nil
}

func (s *Store) save(docs []Document) error {
	if s.Path == "" {
		return nil
	}
	data, err := json.Marshal(docs)
	if err != nil {
		return err
	}
	tmp := s.Path + ".tmp"
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, s.Path)
}

func (s *Store) install(docs []Document) error {
	index := vector.NewStore()
	var owner []int
	for di, d := range docs {
		if len(d.Vecs) != len(d.Chunks) {
			return fmt.Errorf("records: %s has %d vectors for %d chunks", d.ID, len(d.Vecs), len(d.Chunks))
		}
		for ci, c := range d.Chunks {
			if err := index.Add(c, d.Vecs[ci]); err != nil {
				return err
			}
			owner = append(owner, di)
		}
	}
	s.docs, s.index, s.owner = docs, index, owner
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
