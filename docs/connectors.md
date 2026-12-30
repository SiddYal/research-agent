# Connectors and MCP

The agent can research your own documents beside the web, and other AI tools can use the agent.

## Researching your own data

| Connector | Reads | Set up by |
|---|---|---|
| PDF uploads | Text, page by page, so citations name the page. Files up to 10 MB; the file itself isn't kept | Nothing to set up |
| Postgres | Rows matching the research questions, from the tables you pick | You, in the app. Needs `VAULT_KEY` on the server |
| Google Drive | The Docs, PDFs and text files you tick for a question, read-only | The operator: a Google OAuth client and `VAULT_KEY` |
| MCP servers | Whatever the server's search and read tools return | The operator: `MCP_SERVERS` |

Documents join the web results at the search step as ordinary sources, so sanitizing, chunking,
claim extraction and verification work on them unchanged. They stay with the one job; nothing is
indexed across jobs. References name the place in the document: a PDF page or a table row.

**Verification.** Your documents count as authoritative about what they say (quality 0.85), so one
is enough to verify a claim, noted as "from your own documents, not independently checked". A
document containing prompt-injection text loses that standing, like any web page that tries it.

### Adding a connector

Write a class with an `id`, a `label`, an `auth_type`, `list_items` and `fetch`
([connectors/base.py](../research_agent/connectors/base.py)), and register it in
[connectors/hub.py](../research_agent/connectors/hub.py). The graph doesn't change:
`NotesConnector` in the tests is a complete example.

## The agent as an MCP server

`/mcp/` serves four tools over streamable HTTP: `start_research`, `get_status`, `get_report` and
`ask_followup`. Create a token in the app and add the server to an MCP client:

```json
{"mcpServers": {"research-agent": {
  "type": "http",
  "url": "http://localhost:8000/mcp/",
  "headers": {"Authorization": "Bearer ra_..."}}}}
```

The token decides the user. The web API's ownership checks and spend caps apply, with the same rate
limit counted separately. Research started this way approves its own plan.

## Security

- **Credentials** are encrypted with `VAULT_KEY`, kept in the environment, so a copy of the
  database reveals nothing. The user and connector are sealed inside each blob, so one copied to
  another user's row won't open. They never enter the workflow state, and log fields named like
  secrets are blanked.
- **API tokens** are 256 random bits, shown once and stored as SHA-256 hashes. They open only `/mcp/`.
- **Database addresses are typed by users**, so a hosted server refuses private and loopback
  addresses, connects to the exact address it checked, requires TLS, and ignores every connection
  option outside a short list. Queries run in read-only transactions with a timeout. Still give it a
  read-only database user.
- **MCP servers are chosen by the operator only**, because a "command" server runs a program on the
  host. Only the named tools are called, and a server's own tool descriptions never reach a prompt.
- **Drive files are picked, never matched.** A job can open only the files ticked for it. Searching
  Drive by keyword for each question was tried and dropped: in a Drive of long documents it matched
  unrelated files, whose text would have gone to the model provider.
- **Private text and search engines.** Claims and draft sentences from your documents are never
  turned into web searches. Your question and the research plan are.

### Known limits

- Your documents' text goes to the AI model provider, and is stored in the job's saved state and in
  the uploads table without extra encryption.
- Follow-up plans see the report's section titles, which could echo a phrase from a document into
  a web search. Review the plan if that matters.
- Encrypted blobs are only as safe as `VAULT_KEY`: anyone with the key and the database can read them.
