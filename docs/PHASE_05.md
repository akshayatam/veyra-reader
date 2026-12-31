## Phase 05C — Document Context Engine

### Implemented

- Typed heading and paragraph segments
- Section-aware reading context
- Configurable neighboring-segment windows
- Stable segment references within a document version
- Context inspection through the CLI
- Automated context tests

### CLI

```bash
uv run veyra-reader context samples/example.md \
  --at 5 --before 2 --after 2
```

### Current limitations

- Markdown parsing is not fully CommonMark-compliant.
- Only the latest preceding heading is tracked.
- Context windows use segment counts rather than token budgets.
- Segment references may change after document edits.
- No embedding-based retrieval or LLM integration yet.

### Next milestone

Phase 06: Local LLM integration and
document-grounded question answering.
