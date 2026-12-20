# Sinew agent architecture

## Runtime boundaries

The runtime can execute models and graphs locally or expose them to remote callers. The transport and local actor supervisor have distinct responsibilities.

```mermaid
flowchart TD
    Caller[Remote A2A client] --> RPC[A2A JSON-RPC handler]
    RPC --> Check{Valid request?}
    Check -->|No| Error[Protocol error]
    Check -->|Yes| Method[Dispatch supported method]
    Method --> Executor[Configured agent implementation]
    Local[Local application] --> Graph[Graph or model]
    Executor --> Graph
    Graph --> Result[Output or stream]
    Local --> Supervisor[Actor supervisor]
    Supervisor --> Mailbox[Supervised child mailbox]
    Mailbox --> Actor[Actor handler]
    Actor -->|Failure| Policy[Restart policy]
    Policy --> Supervisor
```

See the [A2A server](crates/sinew-a2a/src/server.rs) and [supervisor](crates/sinew-graph/src/actor/supervisor.rs). The [request ID fix](https://github.com/roanbrasil/sinew/pull/242) addresses invalid identifiers on the error path.

## Proposed verified inbox

[PR 241](https://github.com/roanbrasil/sinew/pull/241) introduces an optional local identity check. Check merge status before using the API. A remote A2A connection alone provides no verified inbox guarantee.

```mermaid
sequenceDiagram
    participant Sender
    participant Inbox as Verified inbox
    participant Verifier
    participant Child as Supervised child
    Sender->>Inbox: Signed message
    Inbox->>Inbox: Reserve mailbox capacity
    Inbox->>Verifier: Check trust, recipient and replay
    alt Invalid proof or wrong capability
        Inbox-->>Sender: Reject without delivery
    else Authorized
        Inbox->>Child: Deliver verified text
        Note over Inbox,Child: Inbox keeps verifier across child restarts
    end
```

Replay state lives in memory. Restarting the whole process requires an independent persistence strategy. Mailbox admission does not guarantee successful processing.

## Proposed interoperability

Every dotted arrow below represents future integration. Each role can use another implementation. No connection in this diagram is required to run the local features above.

```mermaid
flowchart TD
    Studio[AIDE or another process editor] -.->|Versioned process| Executor[Independent process executor]
    Executor -.->|Capability and constraints| Selector[AyniMesh or another selector]
    Selector -.->|Eligible offer or no match| Executor
    Executor -.->|Recheck policy and reserve budget| Agreement[Durable agreement]
    Agreement -.->|Authorized A2A request| Runtime[Sinew or another agent runtime]
    Runtime -.->|Task status and evidence| Executor
    Runtime -.->|Optional events| Stream[Chaski or another broker]
    Stream -.->|Redacted progress| Studio
```

For a code review, the executor would send capability requirements before sharing a diff. A no-match response stops automatic dispatch. After approval, a stable agreement ID would bind authorization, the execution attempt and the result. Reconcile uncertain outcomes before retrying. Check protocol versions explicitly and keep credentials and raw documents out of progress events.
