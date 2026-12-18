use sinew_crew::{
    routing::{Profiles, RouteError},
    Crew, Error, Status,
};

fn setup() -> (Crew, Profiles) {
    let mut crew = Crew::default();
    crew.register("dev").unwrap();
    crew.register("qa").unwrap();
    (
        crew,
        Profiles::from([("dev".into(), vec![1., 0.]), ("qa".into(), vec![0., 2.])]),
    )
}

#[test]
fn advice_is_read_only_and_delegation_needs_review() {
    let (mut crew, profiles) = setup();
    let query = [0., 1.];
    assert_eq!(crew.recommend(&query, &profiles).unwrap()[0].agent, "qa");
    assert_eq!(crew.tasks().count(), 0);
    let selected = crew
        .delegate("t", "test", vec![], &query, &profiles, 0.8)
        .unwrap();
    assert_eq!(selected.agent, "qa");
    assert_eq!(crew.status("t"), Ok(Status::AwaitingReview));
    crew.review("t", "alice", true).unwrap();
    assert_eq!(crew.status("t"), Ok(Status::Ready));
}

#[test]
fn abstention_does_not_queue_work() {
    let (mut crew, profiles) = setup();
    for query in [[1., 1.], [-1., 0.]] {
        assert_eq!(
            crew.delegate("t", "test", vec![], &query, &profiles, 0.5),
            Err(RouteError::Abstained)
        );
    }
    assert_eq!(crew.tasks().count(), 0);
}

#[test]
fn invalid_candidates_are_rejected() {
    let (crew, mut profiles) = setup();
    for q in [&[0., 0.][..], &[f32::NAN, 1.], &[1.]] {
        assert_eq!(crew.recommend(q, &profiles), Err(RouteError::InvalidVector));
    }
    profiles.insert("unknown".into(), vec![1., 1.]);
    assert_eq!(
        crew.recommend(&[1., 1.], &profiles),
        Err(RouteError::Crew(Error::UnknownAgent))
    );
}

#[cfg(feature = "frontier")]
#[test]
fn counts_regressions_without_dispatch() {
    use sinew_crew::routing::frontier::{compare, Case};
    let (crew, baseline) = setup();
    let mut candidate = baseline.clone();
    candidate.insert("qa".into(), vec![0., -1.]);
    let r = compare(
        &crew,
        &baseline,
        &candidate,
        &[Case {
            query: vec![0., 1.],
            expected: "qa".into(),
        }],
    )
    .unwrap();
    assert_eq!(
        (r.cases, r.baseline_hits, r.candidate_hits, r.regressions),
        (1, 1, 0, 1)
    );
    assert_eq!(crew.tasks().count(), 0);
}
