package assistant

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRecommendPicksLargestThatFits(t *testing.T) {
	cases := []struct {
		total, avail int64
		want         string
	}{
		{12288, 8000, "gemma3-4b"},
		{8192, 3900, "gemma3-4b"},
		{8192, 3500, "llama32-3b"},
		{4096, 3300, "llama32-3b"},
		{4096, 3000, "qwen3-1.7b"},
		{3072, 2200, "qwen3-1.7b"},
		{2048, 1800, "gemma3-1b"},
	}
	for _, c := range cases {
		m, err := Recommend(c.total, c.avail)
		if err != nil || m.ID != c.want {
			t.Errorf("Recommend(%d,%d) = %v, %v; want %s", c.total, c.avail, m, err, c.want)
		}
	}
}

func TestRecommendRejectsTinyDevice(t *testing.T) {
	for _, c := range [][2]int64{{1024, 800}, {8192, 1500}} {
		if _, err := Recommend(c[0], c[1]); err != ErrNoModelFits {
			t.Fatalf("Recommend(%d,%d) err = %v", c[0], c[1], err)
		}
	}
}

func TestRecommendEmbedderNeedsHeadroom(t *testing.T) {
	chat, _ := Recommend(8192, 6000)
	if RecommendEmbedder(8192, 6000, chat) == nil {
		t.Fatal("want embedder with ample memory")
	}
	if RecommendEmbedder(8192, chat.NeededMB()+100, chat) != nil {
		t.Fatal("want no embedder without headroom")
	}
	small, _ := Recommend(4096, 3500)
	if RecommendEmbedder(4096, 3500, small) != nil {
		t.Fatal("want no embedder on 4 GB devices")
	}
}

func TestCatalogIsOrderedBestFirst(t *testing.T) {
	for i := 1; i < CatalogSize(); i++ {
		if CatalogAt(i).MinTotalMB > CatalogAt(i-1).MinTotalMB {
			t.Fatalf("catalog entry %d needs more memory than %d", i, i-1)
		}
	}
	if CatalogAt(-1) != nil || CatalogAt(CatalogSize()) != nil {
		t.Fatal("out-of-range index must return nil")
	}
}

func TestReadMeminfo(t *testing.T) {
	path := filepath.Join(t.TempDir(), "meminfo")
	data := "MemTotal:        7864320 kB\nMemFree:          100000 kB\nMemAvailable:    3145728 kB\n"
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	mem, err := readMeminfo(path)
	if err != nil || mem.TotalMB != 7680 || mem.AvailMB != 3072 {
		t.Fatalf("mem = %+v, err %v", mem, err)
	}
}
