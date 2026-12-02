use crate::bindings::Windows::Win32::{CO_E_OBJNOTCONNECTED, RPC_E_WRONG_THREAD};
use slotmap::{DefaultKey, SlotMap};
use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::{Rc, Weak},
    thread::{self, LocalKey, ThreadId},
};

pub(crate) type CallbackSlots<T> = RefCell<SlotMap<DefaultKey, Weak<T>>>;

/// Only the registering thread owns or drops the callback's UI state.
pub(crate) struct Registration<T: 'static> {
    slots: &'static LocalKey<CallbackSlots<T>>,
    key: DefaultKey,
    _owner: PhantomData<Rc<T>>,
}

impl<T> Registration<T> {
    pub(crate) fn new(slots: &'static LocalKey<CallbackSlots<T>>, state: &Rc<T>) -> Self {
        let key = slots.with_borrow_mut(|entries| entries.insert(Rc::downgrade(state)));
        Self {
            slots,
            key,
            _owner: PhantomData,
        }
    }

    pub(crate) fn callback(&self) -> UiCallback<T> {
        UiCallback {
            slots: self.slots,
            key: self.key,
            owner: thread::current().id(),
        }
    }
}

impl<T> Drop for Registration<T> {
    fn drop(&mut self) {
        let _ = self
            .slots
            .try_with(|slots| slots.borrow_mut().remove(self.key));
    }
}

/// A COM object can release this token on any thread, including after unregistration.
pub(crate) struct UiCallback<T: 'static> {
    slots: &'static LocalKey<CallbackSlots<T>>,
    key: DefaultKey,
    owner: ThreadId,
}

impl<T> UiCallback<T> {
    pub(crate) fn get(&self) -> windows_core::Result<Rc<T>> {
        if self.owner != thread::current().id() {
            return Err(RPC_E_WRONG_THREAD.into());
        }
        self.slots
            .try_with(|slots| slots.borrow().get(self.key).and_then(Weak::upgrade))
            .ok()
            .flatten()
            .ok_or_else(|| CO_E_OBJNOTCONNECTED.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! { static SLOTS: CallbackSlots<u8> = Default::default(); }

    #[test]
    fn callbacks_only_reach_their_live_registration_on_its_owner_thread() {
        let state = Rc::new(1);
        let registration = Registration::new(&SLOTS, &state);
        let callback = registration.callback();
        let other_thread = registration.callback();
        std::thread::spawn(move || {
            assert_eq!(other_thread.get().unwrap_err().code(), RPC_E_WRONG_THREAD);
        })
        .join()
        .unwrap();

        let in_flight = callback.get().unwrap();
        drop(registration);
        let replacement = Rc::new(2);
        let next = Registration::new(&SLOTS, &replacement);
        assert_eq!(*in_flight, 1);
        assert_eq!(callback.get().unwrap_err().code(), CO_E_OBJNOTCONNECTED);
        assert_eq!(*next.callback().get().unwrap(), 2);
    }
}
