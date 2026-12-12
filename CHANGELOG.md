# Changelog

All notable changes to `llmgw-core` are documented here. Backfilled from
commit history and tag/release state as of 2026-12-07 (head `f65a89d`).
Tags `v0.0.5`/`v0.0.6` exist but have no GitHub releases; the gateway and
the extension both pin core v0.0.7, so no family dependent references
v0.0.5/v0.0.6. The tags are left in place and explained below.

## [Unreleased]

## [0.0.9] - 2026-12-11

### Added

- `Config.RequestBodyTimeout`: when positive, it bounds how long a client
  may take to deliver a request body to the Engine's JSON endpoints. The
  Engine sets it as a per-request read deadline and clears it once the
  body is read, so streamed answers are not cut. Zero, the default,
  imposes no deadline and leaves the embedding server and any proxy to
  govern, as before. The embedding guidance no longer recommends a short
  server-wide `http.Server.ReadTimeout`, which starts at accept time,
  applies to every route on the server, and would refuse legitimate slow
  uploads of bodies up to the 64 MiB cap; it now recommends
  `RequestBodyTimeout` plus `ReadHeaderTimeout` and `IdleTimeout`, and no
  `WriteTimeout`.

### Changed

- Bump `github.com/kayiik/llm-provider-auth` v0.0.2 to v0.0.3. The
  `browseroauth` flow behind `oauthflow` now requires `https` authorize
  and token URLs (plain `http` only for a loopback host) and no longer
  follows redirects on token requests, so an authorization code, client
  secret or refresh token is never replayed to a redirect target.

### Fixed

- Releases are now published by a tag-triggered workflow instead of by
  hand: it validates the tag (strict semver, main head or a resumable
  staged draft, not retracted, newer than the latest published
  release, CHANGELOG section present), runs CI, then stages and
  publishes the release with the CHANGELOG section as notes. CI also
  runs semantic workflow-wiring checks with self-tests against the
  pre-fix shapes from the family release failures. No library
  behaviour change.


## [0.0.8] - 2026-12-11

### Changed
- Bump `github.com/kayiik/llm-translate` v0.0.5 to v0.0.10 (#5). Core
  standalone now runs the fixed response assessment, including the
  `reasoning_details` assessment (Kilo `meta/muse-ember-1.1:free` returns
  encrypted opaque blobs that previously failed every `/v1/messages`
  call) and the earlier `generationId`, `user_tier`, and
  `tool_calls`-null fixes. Gateway builds were already on the newer
  assessment via module version selection; this aligns core itself.
- `Engine` now fails closed without an `Authenticator`: configure
  `Config.Authenticator` or set the explicit `Config.AllowAnonymous`
  opt-in. Previously a missing authenticator silently served an
  `anonymous` principal with the default `AllowAllPolicy`.
- Inbound request bodies on `/v1/chat/completions` and `/v1/messages`
  are capped at 64 MiB (`http.MaxBytesReader`); oversized bodies get
  HTTP 413. Embedders should also set `http.Server.ReadTimeout` /
  `ReadHeaderTimeout` (a library `http.Handler` cannot set those).

### Fixed
- Bump `github.com/gorilla/websocket` v1.5.3 to
  v1.5.4-0.20240701034025-d67f41855da4: GO-2026-6278 (weak PRNG for the
  WebSocket mask key), reachable via `realtimews` and
  `providers.DiscoverAnonymousModels`.
- CI now runs Go 1.27.4 (was 1.27.3): GO-2026-6859 / CVE-2026-97054
  (stdlib `net/http` `MaxBytesReader` header race, fixed in 1.27.4).
  This matters for the new body cap above — embedders should likewise
  build with Go >= 1.27.4 (or >= 1.26.11 on the 1.26 line).
- CI now runs Go 1.27.5 and the indirect `golang.org/x/net`
  requirement is v0.64.0 (#9): six reachable vulnerabilities reported
  by `govulncheck` under Go 1.27.4 (GO-2026-7037, GO-2026-7038,
  GO-2026-7039, GO-2026-7049, GO-2026-7051, GO-2026-7052), the stdlib
  half fixed in Go 1.27.5 and the x/net half in v0.64.0. Embedders
  should build with Go >= 1.27.5.

## [0.0.7] - 2026-11-02

- Merge branch `staging` (`f65a89d`).
- Align published auth and translation dependencies
  (`16ec35c`): llm-provider-auth v0.0.2, llm-translate v0.0.5.
- GitHub release exists.

## [0.0.6] - 2026-10-30

- Preserve terminal usage in prepared streams (`dc06d07`).
- Note: tag `v0.0.6` exists but has no GitHub release.

## [0.0.5] - 2026-10-30

- Preserve native chat surfaces (`7bce362`).
- Note: tag `v0.0.5` exists but has no GitHub release.

## [0.0.4] - 2026-10-23

- Use patched Go toolchain in CI (`ac3cb6c`).
- Merge pull request #3 from staging (`36e8bcd`).
- Align published translation dependency (`1ab8278`).
- Add realtime transport and qualified accounting seams (`e3df63f`).
- Carry multimodal inputs to Gemini and Ollama (`3a23778`).
- Prepare native-first calls and retain source usage (`254fafd`).
- GitHub release exists.

## [0.0.3] - 2026-10-13

- Carry `response_format` to Google as structured output (#2, `12e9972`).
- GitHub release exists.

## [0.0.2] - 2026-10-12

- Carry `response_format` when Chat is served over Responses (#1, `718a5dd`).
- GitHub release exists.

## [0.0.1] - 2026-10-09

- Initial commit (`7e26adb`).
- GitHub release exists.
