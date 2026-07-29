# Professional research chat

> **Synthetic research only. Not for clinical use.**

The project deliberately separates persisted evidence from free-form professional
discussion. This allows a professional operator to have a natural, detailed
conversation with a local Ollama model without letting conversational text become
a workflow fact, approval, or patient message.

## Two separate planes

```text
PERSISTED EVIDENCE PLANE                   EPHEMERAL DISCUSSION PLANE

three validated read tools                explicit professional assertion
        │                                          │
        ▼                                          ▼
application-built grounded claims ──────► copied read-only context
        │                                          │
        ▼                                          ▼
schema-validated draft                    free-form local Ollama chat
        │                                          │
        ▼                                          ▼
append-only SQLite record                 discarded when the process exits
        │                                          │
        └─ human approval gate             └─ optional ignored JSON export
```

The chat session receives a detached Pydantic copy. It has no workflow-service,
database, approval, patient-message, contact, shell, web, or tool-calling
capability. A chat response can therefore discuss the case but cannot change its
state.

## Grounded-claim ledger

Every newly generated structured draft contains an application-built
`grounded_claims` ledger. The model does not author this ledger. Each atomized
claim records:

- a stable claim ID and exact text;
- one evidence class;
- source record identifiers and source field names when case-specific; and
- whether the statement is patient-specific.

The evidence classes are:

- `record_evidence`
- `model_output`
- `clinician_review`
- `general_information`
- `missing_or_unknown`

General information cannot carry record citations or be marked patient-specific.
Every case-specific claim must carry record IDs and source fields. Before
persistence, both the agent and workflow service rebuild the canonical ledger
from the validated case, prediction, and review records and require exact
equality. A provider cannot add, remove, relabel, or rewrite a grounded claim.

Model-authored narrative fields remain advisory prose. They are not promoted to
record evidence merely because they appear in a structured draft, and the
existing explicit approval gate remains required before synthetic
patient-message generation.

## Start a discussion

Professional chat is opt-in during the guided demo:

```bash
python scripts/cxr_cli.py demo \
  --patient-key SYN-000004 \
  --device mps \
  --professional-research-chat
```

Passing `--professional-research-chat` is the explicit assertion that the
operator is using synthetic data for professional research. The CLI displays the
full banner before accepting a question.

For a study that already has a new grounded structured draft:

```bash
python scripts/cxr_cli.py professional-chat \
  --study-id '<study-id>' \
  --operator-assertion PROFESSIONAL-SYNTHETIC-RESEARCH
```

This capability is intentionally local: it is available for loopback Ollama and
the deterministic test mock, not the optional remote provider.

The local model may respond in whatever professional format is useful. It is not
forced into JSON or fixed headings and may discuss interpretations,
differentials, tests, treatments, medications, monitoring, escalation,
alternatives, and uncertainty. Its system contract requires it to keep these
categories distinct:

1. recorded evidence;
2. unconfirmed model output;
3. simulated-clinician review;
4. general information or options; and
5. missing or unknown information.

The distinction prompt reduces category errors but cannot guarantee factual or
medical correctness. The professional remains responsible for checking every
statement against the displayed claim ledger and source records.

## Ephemeral history and optional export

History stays in process memory and is discarded at the end of the chat by
default. It is not added to the SQLite workflow or append-only event history.

To explicitly create a local research artifact during the guided demo:

```bash
python scripts/cxr_cli.py demo \
  --professional-research-chat \
  --export-research-chat
```

For the standalone command, add `--export-transcript`. JSON is written beneath
the configured ignored `artifacts/.../research_chat/` directory. The export is
marked `workflow_record: false` and contains no machine username, hostname, or
hardware identifier. Because it contains operator-entered text, never enter real
patient information and never force-add an export to Git.

## Deliberate limitations

- The assertion is a local operator acknowledgment, not identity verification.
- Provenance labels in generated prose are prompt-enforced, not a factuality
  guarantee.
- The claim ledger grounds known case statements; it is not an external
  literature-citation system.
- Old drafts created before the grounded-ledger schema cannot enter professional
  chat. Generate a new draft from the validated records.
- Optional transcript export is a research artifact, not a clinical audit log.
- No chat output can bypass clinician review or the patient-message approval
  gate.
