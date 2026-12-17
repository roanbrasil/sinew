# sinew-domain

A bounded context owns tools. An agent belongs to exactly one context in a tenant. An explicit contract identifies which fully qualified tool the agent can call, including calls within its own context.

Run the offline example from the workspace root with `cargo run --locked -p sinew-domain --example refund`. The [example map](src/refunds.json) permits risk assessment, requires human review for refund requests up to 50,000 cents and denies direct settlement by Support.

## Authoring contracts

Each context declares an owner, ID, agents and local tool names. IDs use 1–80 ASCII letters, digits, underscores or hyphens. Tool names are qualified as context.tool. Duplicate IDs, duplicate agent/tool grants, missing endpoints and unknown fields invalidate the entire map. A contract mode is allow or ask. Missing contracts deny. When max_cents is present, amount_cents must be a positive integer within the limit. Omission of max_cents leaves argument validation to the owning service and other policies. Every call uses an object as its argument.

## Host integration

Parse a trusted document as Map, validate it with DomainPolicy::try_from and register the resulting Policy with sinew-govern in the corresponding tenant's control plane. Install one map per plane. A mismatched or missing tenant causes a denial, including when multiple policies are composed. Model calls are outside this policy and receive no decision. Use separate model policies.

Bind identity from the authenticated session. Route every tool call through the control plane. Pass the same validated arguments to the executor. An Ask outcome must pause execution until a trusted review is available. Never trust an approval flag from the model. The owning aggregate must still enforce balance, currency, idempotency and concurrent updates. Map ownership describes a boundary and does not isolate databases, memory or processes.

## Domain Studio

Run `cargo run --locked -p sinew-scope -- serve --db studio.db --addr 127.0.0.1:17882`. Open http://127.0.0.1:17882/#/domains. Select a contract, edit the proposed call and simulate. Edit the JSON map to change the example. Export a validated map to keep it. Preview sends the draft to your Scope instance. It never executes tools, stores the map or deploys policy.
