use super::{TryMutex, TryMutexGuard, WakeQueue, WakeRegistration};
use core::{
    future::Future,
    ops::{Deref, DerefMut},
    pin::Pin,
    task::{Context, Poll},
};

pub struct AsyncMutex<T, const N: usize> {
    value: TryMutex<T>,
    waiters: WakeQueue<N>,
}

pub struct AsyncMutexGuard<'a, T, const N: usize> {
    value: Option<TryMutexGuard<'a, T>>,
    waiters: &'a WakeQueue<N>,
}

pub struct AsyncLock<'a, T, const N: usize> {
    mutex: &'a AsyncMutex<T, N>,
    registration: Option<WakeRegistration<'a>>,
}

impl<T, const N: usize> AsyncMutex<T, N> {
    pub const fn new(value: T) -> Self {
        Self {
            value: TryMutex::new(value),
            waiters: WakeQueue::new(),
        }
    }

    pub fn try_lock(&self) -> Option<AsyncMutexGuard<'_, T, N>> {
        Some(AsyncMutexGuard {
            value: Some(self.value.try_lock()?),
            waiters: &self.waiters,
        })
    }

    pub fn lock(&self) -> AsyncLock<'_, T, N> {
        AsyncLock {
            mutex: self,
            registration: None,
        }
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }
}

impl<'a, T, const N: usize> Future for AsyncLock<'a, T, N> {
    type Output = Option<AsyncMutexGuard<'a, T, N>>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Some(guard) = this.mutex.try_lock() {
            this.registration.take();
            return Poll::Ready(Some(guard));
        }
        if this.registration.is_none() {
            this.registration = this.mutex.waiters.listen();
        }
        let Some(registration) = &this.registration else {
            return Poll::Ready(None);
        };
        registration.register(context.waker());
        if let Some(guard) = this.mutex.try_lock() {
            this.registration.take();
            Poll::Ready(Some(guard))
        } else {
            Poll::Pending
        }
    }
}

impl<T, const N: usize> Deref for AsyncMutexGuard<'_, T, N> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value.as_ref().unwrap()
    }
}

impl<T, const N: usize> DerefMut for AsyncMutexGuard<'_, T, N> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_mut().unwrap()
    }
}

impl<T, const N: usize> Drop for AsyncMutexGuard<'_, T, N> {
    fn drop(&mut self) {
        drop(self.value.take());
        self.waiters.wake_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        task::Wake,
    };

    struct Observer {
        mutex: Arc<AsyncMutex<usize, 2>>,
        wakes: AtomicUsize,
    }
    impl Wake for Observer {
        fn wake(self: Arc<Self>) {
            assert!(self.mutex.try_lock().is_some());
            self.wakes.fetch_add(1, Ordering::Release);
        }
    }

    #[test]
    fn cancellation_reuses_capacity_and_unlock_notifies_after_releasing_value() {
        let mutex = Arc::new(AsyncMutex::<usize, 2>::new(0));
        let observer = Arc::new(Observer {
            mutex: mutex.clone(),
            wakes: AtomicUsize::new(0),
        });
        let waker = std::task::Waker::from(observer.clone());
        let mut context = Context::from_waker(&waker);
        let mut held = mutex.try_lock().unwrap();
        *held = 42;
        let mut first = mutex.lock();
        let mut second = mutex.lock();
        assert!(Pin::new(&mut first).poll(&mut context).is_pending());
        assert!(Pin::new(&mut second).poll(&mut context).is_pending());
        assert!(matches!(
            Pin::new(&mut mutex.lock()).poll(&mut context),
            Poll::Ready(None)
        ));
        drop(first);
        let mut replacement = mutex.lock();
        assert!(Pin::new(&mut replacement).poll(&mut context).is_pending());
        drop(replacement);
        drop(held);
        assert_eq!(observer.wakes.load(Ordering::Acquire), 1);
        let Poll::Ready(Some(held)) = Pin::new(&mut second).poll(&mut context) else {
            panic!("notified lock unavailable");
        };
        assert_eq!(*held, 42);
    }
}
