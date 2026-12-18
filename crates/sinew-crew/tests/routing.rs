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

#[test]
fn replay_rechecks_eligibility_and_revisions_without_network() {
    use sinew_crew::routing::{RouteCache, RouteRevision};
    let (crew, mut profiles) = setup();
    let mut cache = RouteCache::default();
    let mut revision = RouteRevision {
        scope: "tenant-a/model-1".into(),
        task: "review-v1".into(),
        capabilities: "skills-v1".into(),
    };
    let q = &[1., 1.];
    let (first, hit) = cache
        .recommend(&crew, &revision, q, &profiles, |_| true)
        .unwrap();
    assert!(!hit);
    assert_eq!(first[0].agent, "dev");
    assert_eq!(first[0].similarity, first[1].similarity);
    let (allowed, hit) = cache
        .recommend(&crew, &revision, q, &profiles, |a| a != "dev")
        .unwrap();
    assert!(hit);
    assert_eq!(allowed, first[1..]);
    assert_eq!(
        cache
            .recommend(&crew, &revision, q, &profiles, |_| false)
            .unwrap(),
        (vec![], true)
    );
    revision.capabilities.push('2');
    assert!(
        !cache
            .recommend(&crew, &revision, q, &profiles, |_| true)
            .unwrap()
            .1
    );
    revision.scope.push('2');
    assert!(
        !cache
            .recommend(&crew, &revision, q, &profiles, |_| true)
            .unwrap()
            .1
    );
    profiles.insert("dev".into(), vec![-1., 0.]);
    let (changed, hit) = cache
        .recommend(&crew, &revision, q, &profiles, |_| true)
        .unwrap();
    assert!(!hit);
    assert_eq!(changed[0].agent, "qa");
    profiles.insert("qa".into(), vec![]);
    assert_eq!(
        cache.recommend(&crew, &revision, q, &profiles, |_| true),
        Err(RouteError::InvalidVector)
    );
}
