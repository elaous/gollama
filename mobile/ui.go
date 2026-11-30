// Package mobile holds the Gio user interface for the on-device medical assistant.
package mobile

import (
	"context"
	"errors"
	"image/color"
	"strings"
	"sync"

	"gioui.org/app"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/unit"
	"gioui.org/widget"
	"gioui.org/widget/material"
)

type Asker interface {
	Ask(question string, l interface{ OnToken(string) }) (string, error)
	Cancel()
	MemoryWarning() string
}

type message struct {
	fromUser bool
	text     string
}

type UI struct {
	asker Asker
	win   *app.Window
	th    *material.Theme

	mu       sync.Mutex
	messages []message
	busy     bool
	stopped  bool

	input  widget.Editor
	send   widget.Clickable
	cancel widget.Clickable
	list   widget.List
}

func New(asker Asker) *UI {
	u := &UI{asker: asker, th: material.NewTheme()}
	u.input.SingleLine = false
	u.list.Axis = layout.Vertical
	return u
}

func (u *UI) Run(win *app.Window) error {
	u.win = win
	var ops op.Ops
	for {
		switch e := win.Event().(type) {
		case app.DestroyEvent:
			return e.Err
		case app.FrameEvent:
			gtx := app.NewContext(&ops, e)
			u.handle(gtx)
			u.layout(gtx)
			e.Frame(gtx.Ops)
		}
	}
}

type tokenSink struct{ u *UI }

func (s tokenSink) OnToken(t string) {
	s.u.mu.Lock()
	s.u.messages[len(s.u.messages)-1].text += t
	s.u.mu.Unlock()
	s.u.win.Invalidate()
}

func (u *UI) handle(gtx layout.Context) {
	if u.cancel.Clicked(gtx) {
		u.mu.Lock()
		u.stopped = true
		u.mu.Unlock()
		u.asker.Cancel()
	}
	if !u.send.Clicked(gtx) {
		return
	}
	question := strings.TrimSpace(u.input.Text())
	warning := u.asker.MemoryWarning()
	u.mu.Lock()
	if question == "" || u.busy {
		u.mu.Unlock()
		return
	}
	u.busy = true
	u.stopped = false
	if warning != "" {
		u.messages = append(u.messages, message{text: "⚠ " + warning})
	}
	u.messages = append(u.messages, message{fromUser: true, text: question}, message{})
	u.mu.Unlock()
	u.input.SetText("")

	go func() {
		u.mu.Lock()
		skip := u.stopped
		u.mu.Unlock()
		var err error = context.Canceled
		if !skip {
			_, err = u.asker.Ask(question, tokenSink{u})
		}
		u.mu.Lock()
		u.busy = false
		switch {
		case errors.Is(err, context.Canceled):
			u.messages[len(u.messages)-1].text += "\n[interrompido]"
		case err != nil:
			u.messages[len(u.messages)-1].text += "\n[erro: " + err.Error() + "]"
		}
		u.mu.Unlock()
		u.win.Invalidate()
	}()
}

func (u *UI) layout(gtx layout.Context) layout.Dimensions {
	u.mu.Lock()
	msgs := append([]message(nil), u.messages...)
	busy := u.busy
	u.mu.Unlock()

	inset := layout.UniformInset(unit.Dp(12))
	return inset.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
			layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				return material.List(u.th, &u.list).Layout(gtx, len(msgs), func(gtx layout.Context, i int) layout.Dimensions {
					return layout.Inset{Bottom: unit.Dp(8)}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
						lbl := material.Body1(u.th, msgs[i].text)
						if msgs[i].fromUser {
							lbl.Color = color.NRGBA{R: 0x1a, G: 0x56, B: 0xdb, A: 0xff}
						}
						return lbl.Layout(gtx)
					})
				})
			}),
			layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Alignment: layout.End}.Layout(gtx,
					layout.Flexed(1, material.Editor(u.th, &u.input, "Pergunte sobre seu histórico").Layout),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions {
						if busy {
							return material.Button(u.th, &u.cancel, "Parar").Layout(gtx)
						}
						return material.Button(u.th, &u.send, "Enviar").Layout(gtx)
					}),
				)
			}),
		)
	})
}
