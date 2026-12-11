package core_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	core "github.com/kayiik/llmgw-core"
	"github.com/kayiik/llmgw-core/providers"
)

type mockProvider struct {
	id           string
	complete     func(context.Context, string, map[string]any, *core.Credential) (map[string]any, error)
	stream       func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error)
	completeCall int
	streamCall   int
}

func (m *mockProvider) Complete(ctx context.Context, model string, payload map[string]any, cred *core.Credential) (map[string]any, error) {
	m.completeCall++
	if m.complete != nil {
		return m.complete(ctx, model, payload, cred)
	}
	return map[string]any{
		"id":      "chatcmpl-test",
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []any{
			map[string]any{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": "Hello from mock provider " + m.id,
				},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     10,
			"completion_tokens": 8,
			"total_tokens":      18,
		},
	}, nil
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func (m *mockProvider) Stream(ctx context.Context, model string, payload map[string]any, cred *core.Credential) (core.StreamIter, error) {
	m.streamCall++
	if m.stream != nil {
		return m.stream(ctx, model, payload, cred)
	}
	return &testStreamIter{}, nil
}

type testStreamIter struct {
	chunks   [][]byte
	err      error
	closeErr error
	closed   bool
}

func (s *testStreamIter) Next() ([]byte, error) {
	if len(s.chunks) == 0 {
		if s.err != nil {
			err := s.err
			s.err = nil
			return nil, err
		}
		return nil, io.EOF
	}
	chunk := s.chunks[0]
	s.chunks = s.chunks[1:]
	return chunk, nil
}

func (s *testStreamIter) Close() error {
	s.closed = true
	return s.closeErr
}

func (m *mockProvider) ListModels(ctx context.Context, cred *core.Credential) ([]core.ModelInfo, error) {
	return []core.ModelInfo{
		{ID: "mock-model", Object: "model", OwnedBy: m.id},
	}, nil
}

func TestEngineChatCompletionsAndAnthropicMessages(t *testing.T) {
	var capturedRecord *core.UsageRecord
	cfg := core.Config{
		AllowAnonymous: true,
		Routes: map[string]core.RouteConfig{
			"smart": {
				Targets: []core.Target{
					{Provider: "mock1", Model: "model-alpha"},
				},
			},
		},
		UsageHook: core.UsageHookFunc(func(ctx context.Context, record core.UsageRecord) {
			capturedRecord = &record
		}),
	}

	engine := core.NewEngine(cfg)
	engine.RegisterProvider("mock1", &mockProvider{id: "mock1"})

	// 1. Test /v1/models
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("GET /v1/models status=%d", w.Code)
	}

	// 2. Test /v1/chat/completions (OpenAI format)
	chatReqBody, _ := json.Marshal(map[string]any{
		"model": "smart",
		"messages": []map[string]string{
			{"role": "user", "content": "hi"},
		},
	})
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatReqBody))
	req.Header.Set("Content-Type", "application/json")
	w = httptest.NewRecorder()
	engine.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status=%d body=%s", w.Code, w.Body.String())
	}
	if capturedRecord == nil || capturedRecord.Provider != "mock1" {
		t.Fatalf("expected usage record captured, got: %+v", capturedRecord)
	}

	// 3. Test /v1/messages (Anthropic Messages API format)
	anthropicReqBody, _ := json.Marshal(map[string]any{
		"model":      "mock1/model-alpha",
		"max_tokens": 1024,
		"messages": []map[string]any{
			{"role": "user", "content": "hello claude"},
		},
	})
	req = httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(anthropicReqBody))
	req.Header.Set("Content-Type", "application/json")
	w = httptest.NewRecorder()
	engine.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("POST /v1/messages status=%d body=%s", w.Code, w.Body.String())
	}

	var anthropicResp map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &anthropicResp); err != nil {
		t.Fatalf("failed unmarshaling anthropic response: %v", err)
	}
	if anthropicResp["role"] != "assistant" {
		t.Fatalf("expected assistant role in anthropic response, got: %+v", anthropicResp)
	}
}

func TestEngineStreamsProviderSSEFrames(t *testing.T) {
	iter := &testStreamIter{chunks: [][]byte{
		[]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n"),
		[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"),
		[]byte("data: [DONE]\n\n"),
	}}
	provider := &mockProvider{id: "stream", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
		return iter, nil
	}}
	engine := core.NewEngine(core.Config{AllowAnonymous: true, Routes: map[string]core.RouteConfig{
		"streaming": {Targets: []core.Target{{Provider: "stream", Model: "exact"}}},
	}})
	engine.RegisterProvider("stream", provider)

	body := []byte(`{"model":"streaming","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, req)

	want := "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n" +
		"data: [DONE]\n\n"
	if w.Code != http.StatusOK || w.Header().Get("Content-Type") != "text/event-stream" || w.Body.String() != want {
		t.Fatalf("stream status=%d headers=%v body=%q", w.Code, w.Header(), w.Body.String())
	}
	if !iter.closed {
		t.Fatal("stream iterator was not closed")
	}
}

func TestEngineChatStreamAcceptsValidDoneSSEField(t *testing.T) {
	iter := &testStreamIter{chunks: [][]byte{[]byte("event: complete\r\ndata:[DONE]\r\n\r\n")}}
	provider := &mockProvider{id: "stream", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
		return iter, nil
	}}
	engine := core.NewEngine(core.Config{AllowAnonymous: true, Routes: map[string]core.RouteConfig{
		"route": {Targets: []core.Target{{Provider: "stream", Model: "exact"}}},
	}})
	engine.RegisterProvider("stream", provider)

	body := []byte(`{"model":"route","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))

	if w.Code != http.StatusOK || w.Body.String() != "event: complete\r\ndata:[DONE]\r\n\r\n" {
		t.Fatalf("status=%d body=%q", w.Code, w.Body.String())
	}
}

func TestEngineChatStreamRejectsInvalidTermination(t *testing.T) {
	tests := []struct {
		name string
		iter *testStreamIter
		want string
	}{
		{name: "EOF before terminal", iter: &testStreamIter{chunks: [][]byte{[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")}}, want: "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"},
		{name: "duplicate terminal", iter: &testStreamIter{chunks: [][]byte{[]byte("data: [DONE]\n\n"), []byte("data: [DONE]\n\n")}}, want: "data: [DONE]\n\n"},
		{name: "event after terminal", iter: &testStreamIter{chunks: [][]byte{[]byte("data: [DONE]\n\n"), []byte("data: {\"late\":true}\n\n")}}, want: "data: [DONE]\n\n"},
		{name: "error after terminal", iter: &testStreamIter{chunks: [][]byte{[]byte("data: [DONE]\n\n")}, err: errors.New("late failure")}, want: "data: [DONE]\n\n"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var record core.UsageRecord
			provider := &mockProvider{id: "stream", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
				return test.iter, nil
			}}
			engine := core.NewEngine(core.Config{
				AllowAnonymous: true,
				Routes:         map[string]core.RouteConfig{"route": {Targets: []core.Target{{Provider: "stream", Model: "exact"}}}},
				UsageHook:      core.UsageHookFunc(func(_ context.Context, usage core.UsageRecord) { record = usage }),
			})
			engine.RegisterProvider("stream", provider)

			body := []byte(`{"model":"route","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
			w := httptest.NewRecorder()
			engine.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))

			if w.Body.String() != test.want {
				t.Fatalf("body=%q, want %q", w.Body.String(), test.want)
			}
			if record.StatusCode != http.StatusBadGateway || record.Error == "" {
				t.Fatalf("usage=%+v, want recorded stream failure", record)
			}
			if !test.iter.closed {
				t.Fatal("stream iterator was not closed")
			}
		})
	}
}

func TestEngineChatStreamReturnsAndRecordsPreOutputError(t *testing.T) {
	streamErr := &providers.InvocationError{Msg: "stream failed", Status: http.StatusUnauthorized}
	iter := &testStreamIter{err: streamErr}
	var record core.UsageRecord
	provider := &mockProvider{id: "stream", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
		return iter, nil
	}}
	engine := core.NewEngine(core.Config{
		AllowAnonymous: true,
		Routes:         map[string]core.RouteConfig{"route": {Targets: []core.Target{{Provider: "stream", Model: "exact"}}}},
		UsageHook:      core.UsageHookFunc(func(_ context.Context, usage core.UsageRecord) { record = usage }),
	})
	engine.RegisterProvider("stream", provider)

	body := []byte(`{"model":"route","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))

	if w.Code != http.StatusBadGateway || !strings.Contains(w.Body.String(), streamErr.Error()) {
		t.Fatalf("status=%d body=%q", w.Code, w.Body.String())
	}
	if record.Provider != "stream" || record.Model != "exact" || record.Error != streamErr.Error() {
		t.Fatalf("usage=%+v", record)
	}
	if !iter.closed {
		t.Fatal("stream iterator was not closed")
	}
}

func TestEngineDoesNotFailOverCallerCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	first := &mockProvider{id: "first", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
		cancel()
		return nil, context.Canceled
	}}
	second := &mockProvider{id: "second", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
		return nil, errors.New("second target must not run")
	}}
	engine := core.NewEngine(core.Config{AllowAnonymous: true, Routes: map[string]core.RouteConfig{
		"route": {Targets: []core.Target{{Provider: "first", Model: "one"}, {Provider: "second", Model: "two"}}},
	}})
	engine.RegisterProvider("first", first)
	engine.RegisterProvider("second", second)

	body := []byte(`{"model":"route","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)).WithContext(ctx)
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, req)

	if w.Code != http.StatusBadGateway || first.streamCall != 1 || second.streamCall != 0 {
		t.Fatalf("status=%d first calls=%d second calls=%d", w.Code, first.streamCall, second.streamCall)
	}
}

func TestEngineFailsOverLegacyProviderFailuresInOrder(t *testing.T) {
	tests := []struct {
		name     string
		provider any
	}{
		{
			name: "openai rate limit",
			provider: providers.NewOpenAIProvider("openai", "http://upstream.invalid", "none", &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: http.StatusTooManyRequests, Body: io.NopCloser(strings.NewReader("limited")), Header: make(http.Header)}, nil
			})}),
		},
		{
			name: "anthropic server error",
			provider: providers.NewAnthropicProvider("anthropic", "http://upstream.invalid", "key", &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: http.StatusServiceUnavailable, Body: io.NopCloser(strings.NewReader("unavailable")), Header: make(http.Header)}, nil
			})}),
		},
		{
			name: "openai transport timeout",
			provider: providers.NewOpenAIProvider("openai", "http://upstream.invalid", "none", &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
				return nil, context.DeadlineExceeded
			})}),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			fallback := &mockProvider{id: "fallback"}
			engine := core.NewEngine(core.Config{AllowAnonymous: true, Routes: map[string]core.RouteConfig{
				"route": {Targets: []core.Target{{Provider: "first", Model: "one"}, {Provider: "fallback", Model: "two"}}},
			}})
			engine.RegisterProvider("first", test.provider)
			engine.RegisterProvider("fallback", fallback)

			body := []byte(`{"model":"route","messages":[{"role":"user","content":"hi"}]}`)
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
			w := httptest.NewRecorder()
			engine.ServeHTTP(w, req)

			if w.Code != http.StatusOK || fallback.completeCall != 1 {
				t.Fatalf("status=%d fallback calls=%d body=%s", w.Code, fallback.completeCall, w.Body.String())
			}
		})
	}
}

func TestEngineDoesNotFailOverLegacyProviderAuthFailure(t *testing.T) {
	first := providers.NewOpenAIProvider("openai", "http://upstream.invalid", "key", &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusUnauthorized, Body: io.NopCloser(strings.NewReader("unauthorized")), Header: make(http.Header)}, nil
	})})
	fallback := &mockProvider{id: "fallback"}
	engine := core.NewEngine(core.Config{AllowAnonymous: true, Routes: map[string]core.RouteConfig{
		"route": {Targets: []core.Target{{Provider: "first", Model: "one"}, {Provider: "fallback", Model: "two"}}},
	}})
	engine.RegisterProvider("first", first)
	engine.RegisterProvider("fallback", fallback)

	body := []byte(`{"model":"route","messages":[{"role":"user","content":"hi"}]}`)
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body)))

	if w.Code != http.StatusBadGateway || fallback.completeCall != 0 {
		t.Fatalf("status=%d fallback calls=%d body=%s", w.Code, fallback.completeCall, w.Body.String())
	}
}

func TestEngineAnthropicTranslationReceivesFramedProviderSSE(t *testing.T) {
	stream := "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: [DONE]\n\n"
	provider := providers.NewOpenAIProvider("openai", "http://upstream.invalid", "none", &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: &chunkedReadCloser{chunks: [][]byte{
			[]byte(stream[:17]), []byte(stream[17:43]), []byte(stream[43:]),
		}}, Header: http.Header{"Content-Type": []string{"text/event-stream"}}}, nil
	})})
	engine := core.NewEngine(core.Config{AllowAnonymous: true})
	engine.RegisterProvider("openai", provider)

	body := []byte(`{"model":"openai/exact","stream":true,"max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`)
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(body)))

	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "hello") || !strings.Contains(w.Body.String(), " world") {
		t.Fatalf("status=%d body=%q", w.Code, w.Body.String())
	}
}

func TestEngineAnthropicTranslationDoesNotStopAfterSourceFailure(t *testing.T) {
	tests := []struct {
		name       string
		ctx        context.Context
		iter       *testStreamIter
		wantStatus int
		wantError  bool
	}{
		{name: "iterator error before output", ctx: context.Background(), iter: &testStreamIter{err: errors.New("read failed")}, wantStatus: http.StatusBadGateway},
		{name: "iterator error after output", ctx: context.Background(), iter: &testStreamIter{chunks: [][]byte{[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")}, err: errors.New("read failed")}, wantStatus: http.StatusOK, wantError: true},
		{name: "truncated EOF", ctx: context.Background(), iter: &testStreamIter{chunks: [][]byte{[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")}}, wantStatus: http.StatusOK, wantError: true},
	}
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	tests = append(tests, struct {
		name       string
		ctx        context.Context
		iter       *testStreamIter
		wantStatus int
		wantError  bool
	}{name: "caller cancellation", ctx: canceled, iter: &testStreamIter{err: context.Canceled}, wantStatus: http.StatusBadGateway})
	tests = append(tests, struct {
		name       string
		ctx        context.Context
		iter       *testStreamIter
		wantStatus int
		wantError  bool
	}{name: "caller cancellation after output", ctx: canceled, iter: &testStreamIter{chunks: [][]byte{[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")}, err: context.Canceled}, wantStatus: http.StatusOK})

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			provider := &mockProvider{id: "stream", stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
				return test.iter, nil
			}}
			engine := core.NewEngine(core.Config{AllowAnonymous: true})
			engine.RegisterProvider("stream", provider)

			body := []byte(`{"model":"stream/exact","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
			w := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(body)).WithContext(test.ctx)
			engine.ServeHTTP(w, req)

			if w.Code != test.wantStatus {
				t.Fatalf("status=%d body=%q", w.Code, w.Body.String())
			}
			if strings.Contains(w.Body.String(), "message_stop") {
				t.Fatalf("source failure was translated to success: %q", w.Body.String())
			}
			if got := strings.Contains(w.Body.String(), "event: error"); got != test.wantError {
				t.Fatalf("error event present=%v, want %v; body=%q", got, test.wantError, w.Body.String())
			}
			if !test.iter.closed {
				t.Fatal("stream iterator was not closed")
			}
		})
	}
}

type chunkedReadCloser struct {
	chunks [][]byte
}

func (r *chunkedReadCloser) Read(p []byte) (int, error) {
	if len(r.chunks) == 0 {
		return 0, io.EOF
	}
	chunk := r.chunks[0]
	r.chunks = r.chunks[1:]
	return copy(p, chunk), nil
}

func (*chunkedReadCloser) Close() error { return nil }

func TestEngineRejectsUnauthenticatedRequestsByDefault(t *testing.T) {
	engine := core.NewEngine(core.Config{Routes: map[string]core.RouteConfig{
		"route": {Targets: []core.Target{{Provider: "mock1", Model: "model-alpha"}}},
	}})
	engine.RegisterProvider("mock1", &mockProvider{id: "mock1"})

	// The unauthenticated health endpoint stays open for liveness probes.
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("GET /healthz status=%d, want %d", w.Code, http.StatusOK)
	}

	for _, tc := range []struct {
		method, path, body string
	}{
		{http.MethodGet, "/v1/models", ""},
		{http.MethodPost, "/v1/chat/completions", `{"model":"route","messages":[{"role":"user","content":"hi"}]}`},
		{http.MethodPost, "/v1/messages", `{"model":"mock1/model-alpha","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`},
	} {
		var body io.Reader
		if tc.body != "" {
			body = strings.NewReader(tc.body)
		}
		w := httptest.NewRecorder()
		engine.ServeHTTP(w, httptest.NewRequest(tc.method, tc.path, body))
		if w.Code != http.StatusUnauthorized {
			t.Fatalf("%s %s status=%d, want %d (body=%s)", tc.method, tc.path, w.Code, http.StatusUnauthorized, w.Body.String())
		}
	}
}

func TestEngineAllowAnonymousOptIn(t *testing.T) {
	engine := core.NewEngine(core.Config{AllowAnonymous: true})
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("GET /v1/models status=%d, want %d", w.Code, http.StatusOK)
	}
}

func TestEngineAuthenticatorErrorReturns401(t *testing.T) {
	engine := core.NewEngine(core.Config{
		AllowAnonymous: true, // must not rescue a configured authenticator that rejects
		Authenticator: core.AuthenticatorFunc(func(r *http.Request) (*core.Principal, error) {
			return nil, errors.New("bad token")
		}),
	})
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if w.Code != http.StatusUnauthorized {
		t.Fatalf("GET /v1/models status=%d, want %d", w.Code, http.StatusUnauthorized)
	}
}

func TestEngineRejectsOversizedBodies(t *testing.T) {
	engine := core.NewEngine(core.Config{AllowAnonymous: true})
	engine.RegisterProvider("mock1", &mockProvider{id: "mock1"})

	// One byte over the cap; content is irrelevant — the cap is enforced
	// before JSON parsing.
	oversized := make([]byte, core.MaxRequestBodyBytes+1)
	for i := range oversized {
		oversized[i] = ' '
	}
	copy(oversized, `{"model":"mock1/model-alpha","messages":[]}`)

	for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
		w := httptest.NewRecorder()
		engine.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, bytes.NewReader(oversized)))
		if w.Code != http.StatusRequestEntityTooLarge {
			t.Fatalf("POST %s status=%d, want %d (body=%q)", path, w.Code, http.StatusRequestEntityTooLarge, w.Body.String())
		}
	}
}

// pausingStreamIter emits one chunk per pause, so a stream outlives a
// short body deadline several times over.
type pausingStreamIter struct {
	pause time.Duration
	left  int
}

func (s *pausingStreamIter) Next() ([]byte, error) {
	if s.left < 0 {
		return nil, io.EOF
	}
	if s.left == 0 {
		s.left--
		return []byte("data: [DONE]\n\n"), nil
	}
	s.left--
	time.Sleep(s.pause)
	return []byte("data: {\"choices\":[{\"delta\":{\"content\":\"chunk\"}}]}\n\n"), nil
}

func (s *pausingStreamIter) Close() error { return nil }

// bodyDeadlineEngine serves an Engine with the given body timeout on a
// real socket: a ResponseRecorder has no connection deadline to observe.
func bodyDeadlineEngine(t *testing.T, timeout time.Duration) string {
	t.Helper()
	engine := core.NewEngine(core.Config{
		AllowAnonymous:     true,
		RequestBodyTimeout: timeout,
		Routes: map[string]core.RouteConfig{
			"smart": {Targets: []core.Target{{Provider: "mock1", Model: "model-alpha"}}},
		},
	})
	engine.RegisterProvider("mock1", &mockProvider{
		id: "mock1",
		stream: func(context.Context, string, map[string]any, *core.Credential) (core.StreamIter, error) {
			return &pausingStreamIter{pause: 250 * time.Millisecond, left: 4}, nil
		},
	})
	server := httptest.NewServer(engine)
	t.Cleanup(server.Close)
	return strings.TrimPrefix(server.URL, "http://")
}

func rawExchange(t *testing.T, addr, head string) (string, time.Duration) {
	t.Helper()
	conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	started := time.Now()
	if _, err := io.WriteString(conn, head); err != nil {
		t.Fatal(err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
	answer, err := io.ReadAll(conn)
	if err != nil {
		t.Fatalf("reading answer: %v (got %q)", err, answer)
	}
	return string(answer), time.Since(started)
}

// With RequestBodyTimeout set, a client that sends headers and then
// trickles its body forever is cut off and answered, instead of holding
// the handler and the connection under the size cap alone.
func TestEngineRequestBodyTimeoutCutsAStalledBody(t *testing.T) {
	answer, elapsed := rawExchange(t, bodyDeadlineEngine(t, 250*time.Millisecond),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: engine.test\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{\"model\":")
	if !strings.Contains(answer, "400") || !strings.Contains(answer, "read request body failed") {
		t.Fatalf("answer %q", answer)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("stalled body held the handler for %s", elapsed)
	}
}

// The deadline bounds the body's arrival, not the answer: once the body
// is in, a streamed response may outlive it several times over.
func TestEngineStreamAfterTheBodyArrivesIsNotCut(t *testing.T) {
	body := `{"model":"smart","stream":true,"messages":[]}`
	answer, _ := rawExchange(t, bodyDeadlineEngine(t, 250*time.Millisecond),
		"POST /v1/chat/completions HTTP/1.1\r\nHost: engine.test\r\nContent-Type: application/json\r\nContent-Length: "+
			strconv.Itoa(len(body))+"\r\nConnection: close\r\n\r\n"+body)
	if strings.Count(answer, `"content":"chunk"`) != 4 || !strings.Contains(answer, "data: [DONE]") {
		t.Fatalf("stream cut short: %q", answer)
	}
}

// Zero, the default, imposes no deadline: a body delivered slowly but
// completely is served, leaving the embedding server and any proxy to
// govern. The pause exceeds the deadline the other tests configure.
func TestEngineWithoutRequestBodyTimeoutServesASlowBody(t *testing.T) {
	addr := bodyDeadlineEngine(t, 0)
	conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	body := `{"model":"smart","messages":[]}`
	head := "POST /v1/chat/completions HTTP/1.1\r\nHost: engine.test\r\nContent-Type: application/json\r\nContent-Length: " +
		strconv.Itoa(len(body)) + "\r\nConnection: close\r\n\r\n"
	if _, err := io.WriteString(conn, head+body[:10]); err != nil {
		t.Fatal(err)
	}
	time.Sleep(600 * time.Millisecond)
	if _, err := io.WriteString(conn, body[10:]); err != nil {
		t.Fatal(err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
	answer, err := io.ReadAll(conn)
	if err != nil {
		t.Fatalf("reading answer: %v (got %q)", err, answer)
	}
	if !strings.Contains(string(answer), "200") || !strings.Contains(string(answer), "Hello from mock provider") {
		t.Fatalf("answer %q", answer)
	}
}
