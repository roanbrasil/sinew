//! Opt-in authentication at the admission boundary of a supervised actor.

use super::{Actor, ActorError, RestartPolicy, SupervisedRef, SupervisorBuilder};
use sinew_core::identity::{AgentCredentials, IdentityError, MessageVerifier, SignedMessage};

/// A text delivery authenticated for this mailbox. Only the inbox constructs it.
pub struct VerifiedText {
    sender: String,
    content: String,
}

impl VerifiedText {
    pub fn sender(&self) -> &str {
        &self.sender
    }
    pub fn content(&self) -> &str {
        &self.content
    }
}

#[derive(Debug, thiserror::Error)]
pub enum InboxError {
    #[error("mailbox name and required capability must be nonempty")]
    InvalidPolicy,
    #[error("message authentication failed: {0}")]
    Authentication(#[from] IdentityError),
    #[error("sender lacks the required mailbox capability")]
    Forbidden,
    #[error(transparent)]
    Delivery(#[from] ActorError),
}

/// A sender handle without a raw mailbox accessor. Clones share the replay cache.
#[derive(Clone)]
pub struct VerifiedInbox {
    target: SupervisedRef<VerifiedText>,
    verifier: MessageVerifier,
    capability: String,
}

impl SupervisorBuilder {
    /// Registers a child accepting authenticated text only. Use a unique, stable
    /// actor ID across trust domains. Keep the verifier alive across restarts.
    pub fn verified_child<A, F>(
        self,
        id: impl Into<String>,
        capacity: usize,
        policy: RestartPolicy,
        verifier: MessageVerifier,
        capability: impl Into<String>,
        factory: F,
    ) -> Result<(Self, VerifiedInbox), InboxError>
    where
        A: Actor<Message = VerifiedText>,
        F: Fn() -> A + Send + Sync + 'static,
    {
        let id = id.into();
        let capability = capability.into();
        if id.trim().is_empty() || capability.trim().is_empty() {
            return Err(InboxError::InvalidPolicy);
        }
        let (builder, target) = self.child(id, capacity, policy, factory);
        Ok((
            builder,
            VerifiedInbox {
                target,
                verifier,
                capability,
            },
        ))
    }
}

impl VerifiedInbox {
    pub fn id(&self) -> &str {
        self.target.id()
    }

    /// Sign a local message for this exact recipient.
    pub async fn send(&self, sender: &AgentCredentials, content: String) -> Result<(), InboxError> {
        let proof = sender.sign_message(self.id(), None, &content)?;
        self.deliver(&proof, content).await
    }

    /// Accept a signed envelope from a transport. Reserve before verification so
    /// cancellation under backpressure cannot consume a valid nonce.
    pub async fn deliver(&self, proof: &SignedMessage, content: String) -> Result<(), InboxError> {
        let closed = || ActorError::MailboxClosed(self.id().to_owned());
        let actor = self.target.current().ok_or_else(closed)?;
        let slot = actor.tx.reserve().await.map_err(|_| closed())?;
        let verified = self
            .verifier
            .verify_for(proof, &content, None, Some(self.id()))?;
        if !verified.has_authority(&self.capability) {
            return Err(InboxError::Forbidden);
        }
        slot.send(VerifiedText {
            sender: verified.sender().to_owned(),
            content,
        });
        Ok(())
    }
}
