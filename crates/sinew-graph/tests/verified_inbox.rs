#![cfg(feature = "identity")]

use async_trait::async_trait;
use sinew_core::identity::{
    AgentCredentials, AgentIdentity, AgentKey, MessageVerifier, TrustStore,
};
use sinew_graph::actor::{
    Actor, ActorContext, InboxError, RestartPolicy, Supervisor, SupervisorEvent, VerifiedText,
};
use tokio::sync::mpsc;

struct Receiver(mpsc::UnboundedSender<(String, String)>);

#[async_trait]
impl Actor for Receiver {
    type Message = VerifiedText;
    async fn handle(
        &mut self,
        msg: VerifiedText,
        _: &mut ActorContext<VerifiedText>,
    ) -> Result<(), String> {
        if msg.content() == "restart" {
            return Err("simulated crash".into());
        }
        self.0
            .send((msg.sender().into(), msg.content().into()))
            .unwrap();
        Ok(())
    }
}

#[tokio::test]
async fn signed_mailbox_enforces_scope_recipient_content_and_revocation() {
    let issuer = AgentKey::from_bytes(&[1; 32]);
    let trust = TrustStore::new().trust(issuer.public_key());
    let key = AgentKey::from_bytes(&[2; 32]);
    let doc = AgentIdentity::new("reporter", key.public_key())
        .capability("audit:write")
        .sign(&issuer)
        .unwrap();
    let sender = AgentCredentials::new(key, doc).unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (notify, mut restarts) = mpsc::unbounded_channel();
    let (builder, inbox) = Supervisor::builder("root")
        .on_event(move |event| {
            if let SupervisorEvent::Restarted { child, .. } = event {
                let _ = notify.send(child);
            }
        })
        .verified_child(
            "audit",
            4,
            RestartPolicy::Permanent,
            MessageVerifier::new(trust.clone()),
            "audit:write",
            move || Receiver(tx.clone()),
        )
        .unwrap();
    let (other, _) = mpsc::unbounded_channel();
    let (builder, admin) = builder
        .verified_child(
            "admin",
            4,
            RestartPolicy::Permanent,
            MessageVerifier::new(trust.clone()),
            "audit:admin",
            move || Receiver(other.clone()),
        )
        .unwrap();
    let handle = builder.start().await;
    let proof = sender.sign_message("audit", None, "event").unwrap();
    assert!(admin.deliver(&proof, "event".into()).await.is_err());
    assert!(inbox.deliver(&proof, "altered".into()).await.is_err());
    inbox.deliver(&proof, "event".into()).await.unwrap();
    assert!(inbox.clone().deliver(&proof, "event".into()).await.is_err());
    assert!(matches!(
        admin.send(&sender, "event".into()).await,
        Err(InboxError::Forbidden)
    ));
    inbox.send(&sender, "restart".into()).await.unwrap();
    let restarted = tokio::time::timeout(std::time::Duration::from_secs(5), restarts.recv())
        .await
        .unwrap();
    assert_eq!(restarted.as_deref(), Some("audit"));
    assert!(matches!(
        inbox.deliver(&proof, "event".into()).await,
        Err(InboxError::Authentication(_))
    ));
    inbox.send(&sender, "after".into()).await.unwrap();
    trust.revoke_agent("reporter");
    assert!(inbox.send(&sender, "revoked".into()).await.is_err());
    assert_eq!(
        rx.recv().await.unwrap(),
        ("reporter".into(), "event".into())
    );
    assert_eq!(
        rx.recv().await.unwrap(),
        ("reporter".into(), "after".into())
    );
    handle.shutdown().await;
    assert!(rx.try_recv().is_err());
    assert!(matches!(
        inbox.send(&sender, "closed".into()).await,
        Err(InboxError::Delivery(_))
    ));
}
