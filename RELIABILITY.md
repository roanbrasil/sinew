# Bound retries across cloned policies and saturate extreme backoff values

## Operation

Create `RetryPolicy::new(3).with_shared_budget(5)` once per operation. Clone it for each participating agent. The initial call is free. Each scheduled retry consumes a shared unit after the local limit and error predicate pass. Cancellation during backoff does not refund the unit. Extreme durations saturate at the configured limit.

## Verification

```sh
cargo test -p sinew-core --lib
```

The targeted local suites passed 174 tests.

## Recovery and scope

Omit with_shared_budget to restore independent limits. Clones share memory only within one process. Use idempotency keys for side effects. The budget does not coordinate distributed agents.
