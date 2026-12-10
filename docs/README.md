# Universal Brain Extensions — Product Specification

Product strategy · Requirements · Architecture · UI/UX · Delivery roadmap

> This repository ships open-source extensions for Meta's Universal Brain
> Model — **Studio** (desktop), **Pipeline** (`packages/pipeline`) and
> **Engine** (`packages/engine`). This spec covers the Studio desktop app
> primarily; the Pipeline docs live in `packages/landing/md/docs/pipeline/`.

> The normative implementation set is [`00`–`12`](#normative-documents).
> Where this document and the numbered documents disagree on implementation
> detail, the numbered documents govern.

## Normative documents

| #   | Document                                                 | Governs                                                |
| --- | -------------------------------------------------------- | ------------------------------------------------------ |
| 00  | [`00-overview.md`](00-overview.md)                       | Product vision and scope                               |
| 01  | [`01-requirements.md`](01-requirements.md)               | Functional/non-functional requirements (`FR-`, `NFR-`) |
| 02  | [`02-features.md`](02-features.md)                       | User-visible behaviour                                 |
| 03  | [`03-user-stories.md`](03-user-stories.md)               | User goals and acceptance scenarios                    |
| 04  | [`04-architecture.md`](04-architecture.md)               | Component boundaries, worker protocol                  |
| 05  | [`05-data-model.md`](05-data-model.md)                   | Projects, jobs, engine payloads                        |
| 06  | [`06-api-specification.md`](06-api-specification.md)     | Tauri commands and engine RPC contract                 |
| 07  | [`07-ui-ux-design.md`](07-ui-ux-design.md)               | Shell layout, navigation, theme                        |
| 08  | [`08-tech-stack.md`](08-tech-stack.md)                   | Allowed and forbidden technologies                     |
| 09  | [`09-testing-strategy.md`](09-testing-strategy.md)       | What is tested and how                                 |
| 10  | [`10-implementation-plan.md`](10-implementation-plan.md) | Phased delivery                                        |
| 11  | [`11-deployment.md`](11-deployment.md)                   | Packaging and distribution                             |
| 12  | [`12-operations.md`](12-operations.md)                   | Dev workflow, debugging, known sharp edges             |
