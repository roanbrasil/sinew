//! Property-style invariant tests for `sinew-graph` reducers and checkpoints
//! without adding an external `proptest` dependency.

use serde::{Deserialize, Serialize};
use sinew_graph::{Checkpoint, Checkpointer, MemoryCheckpointer, Reduce};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CounterState {
    items: Vec<i32>,
    total: i32,
}

impl Reduce for CounterState {
    fn reduce(base: &Self, mut acc: Self, branch: Self) -> Self {
        let mut items = acc.items;
        items.extend_from_slice(&branch.items[base.items.len().min(branch.items.len())..]);
        acc.items = items;
        acc.total = acc
            .total
            .wrapping_add(branch.total.wrapping_sub(base.total));
        acc
    }
}

fn lcg(state: &mut u64) -> i32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*state >> 32) as i32) % 100
}

#[test]
fn reducer_is_associative_across_deterministic_samples() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let base = CounterState {
        items: vec![0],
        total: 0,
    };
    for _ in 0..200 {
        let a = CounterState {
            items: vec![0, lcg(&mut seed)],
            total: lcg(&mut seed),
        };
        let b = CounterState {
            items: vec![0, lcg(&mut seed)],
            total: lcg(&mut seed),
        };
        let c = CounterState {
            items: vec![0, lcg(&mut seed)],
            total: lcg(&mut seed),
        };

        // Comparing left-fold vs right-fold over delta branches
        let left = CounterState::reduce(
            &base,
            CounterState::reduce(&base, a.clone(), b.clone()),
            c.clone(),
        );
        let right = CounterState::reduce(&base, a, CounterState::reduce(&base, b, c));
        assert_eq!(left, right);
    }
}

#[tokio::test]
async fn memory_checkpointer_round_trips_state() {
    let cp = MemoryCheckpointer::new();
    let mut seed = 42u64;
    for step in 0..25usize {
        let state = CounterState {
            items: vec![lcg(&mut seed), step as i32],
            total: (step as i32) * 10,
        };
        let checkpoint = Checkpoint::new(
            "thread-invariants",
            step,
            vec![],
            serde_json::to_value(&state).unwrap(),
        );
        let id = checkpoint.checkpoint_id.clone();
        cp.put(checkpoint).await.unwrap();
        let loaded = cp
            .get("thread-invariants", &id)
            .await
            .unwrap()
            .expect("saved checkpoint");
        let decoded: CounterState = serde_json::from_value(loaded.state).unwrap();
        assert_eq!(decoded, state);
    }
}
