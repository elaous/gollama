package tools

import (
	"context"
	"encoding/json"
	"time"
)

func Clock(now func() time.Time) Tool {
	return Func{
		Name:        "clock",
		Description: "Returns the current date and time in RFC 3339 format.",
		Fn: func(context.Context, json.RawMessage) (string, error) {
			return now().Format(time.RFC3339), nil
		},
	}
}
