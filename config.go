package core

import (
	"time"
)

// ProviderConfig configures a single upstream provider backend.
type ProviderConfig struct {
	Type          string            `json:"type"`                     // "openai_compatible", "anthropic", "googleai", "ollama", "elevenlabs", "mimo", "github_copilot", "codex", "edgetts"
	BaseURL       string            `json:"base_url,omitempty"`       // Upstream base endpoint
	APIKey        string            `json:"api_key,omitempty"`        // Static API key or token
	Timeout       time.Duration     `json:"timeout,omitempty"`        // Request timeout
	Headers       map[string]string `json:"headers,omitempty"`        // Extra HTTP headers
	AllowedModels []string          `json:"allowed_models,omitempty"` // Whitelist of models
	Disabled      bool              `json:"disabled,omitempty"`       // Disable provider
}

// RouteConfig configures an alias (failover chain) across multiple provider targets.
type RouteConfig struct {
	Targets     []Target `json:"targets"`               // Ordered targets to try
	Fallback    bool     `json:"fallback,omitempty"`    // Fall back to subsequent targets on error
	Description string   `json:"description,omitempty"` // User-facing description
}

// Config configures the core LLM Gateway engine.
type Config struct {
	Providers    map[string]ProviderConfig `json:"providers"`
	Routes       map[string]RouteConfig    `json:"routes"`
	DefaultRoute string                    `json:"default_route,omitempty"`

	// Pluggable extension hooks
	Authenticator      Authenticator
	PolicyGate         PolicyGate
	CredentialResolver CredentialResolver
	UsageHook          UsageHook

	// AllowAnonymous explicitly opts in to serving requests without an
	// Authenticator. When Authenticator is nil and AllowAnonymous is false
	// (the default), the Engine rejects every authenticated route with
	// HTTP 401 instead of silently serving an "anonymous" principal.
	AllowAnonymous bool

	// RequestBodyTimeout, when positive, bounds how long a client may
	// take to deliver a request body to the Engine's JSON endpoints
	// (/v1/chat/completions and /v1/messages) once its headers are in.
	// The Engine sets it as a per-request read deadline and clears it as
	// soon as the body is read, so a streamed answer that runs longer is
	// not cut. Zero, the default, imposes no deadline: the embedding
	// server's own settings and any proxy in front govern. Size it for
	// the largest legitimate body (see MaxRequestBodyBytes) over the
	// slowest legitimate link; a body that stalls or trickles past it is
	// answered 400. Setting it takes over the connection's read deadline
	// for those endpoints while the body arrives, superseding a
	// server-wide http.Server.ReadTimeout for that phase.
	RequestBodyTimeout time.Duration
}
