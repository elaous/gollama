package llamacpp

import (
	"regexp"
	"strings"
	"unicode/utf8"
)

var controlTokens = regexp.MustCompile(`<\|[^>]{0,40}\|>|</?(?:start_of_turn|end_of_turn|bos|eos|s)>`)

// neutralize breaks control-token markers so record text cannot forge chat turns.
func neutralize(s string) string {
	return controlTokens.ReplaceAllStringFunc(s, func(m string) string {
		return strings.Replace(m, "<", "< ", 1)
	})
}

func completeUTF8Prefix(b []byte) int {
	for back := 1; back <= utf8.UTFMax && back <= len(b); back++ {
		if utf8.RuneStart(b[len(b)-back]) {
			if utf8.FullRune(b[len(b)-back:]) {
				return len(b)
			}
			return len(b) - back
		}
	}
	return len(b)
}

func validUTF8(b []byte) string {
	return strings.ToValidUTF8(string(b), "�")
}
