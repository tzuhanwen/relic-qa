import asyncio
from collections.abc import AsyncIterator
from functools import wraps
from typing import (
    Awaitable,
    Callable,
    Generator,
    Generic,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypeVar,
)

T = TypeVar("T")
P = ParamSpec("P")
R = TypeVar("R", covariant=True)

AsyncFn: TypeAlias = Callable[P, Awaitable[R]]
AsyncItrFn: TypeAlias = Callable[P, AsyncIterator[R]]


class _SyncifyAwaitable(Generic[T, P, R]):
    """A descriptor that wraps an async method into a sync method at bind time."""

    def __init__(
        self,
        async_getter: Callable[[T], AsyncFn[P, R]],
        loop_getter: Callable[[T], asyncio.AbstractEventLoop],
    ) -> None:

        self.async_getter = async_getter
        self.loop_getter = loop_getter

    def _wrap_awaitable(
        self, fn: AsyncFn[P, R], loop: asyncio.AbstractEventLoop
    ) -> Callable[P, R]:
        @wraps(fn)
        def sync_call(*args: P.args, **kwargs: P.kwargs) -> R:

            return loop.run_until_complete(fn(*args, **kwargs))

        return sync_call

    def __get__(self, instance: T, owner: type[T]):
        async_fn = self.async_getter(instance)
        loop = self.loop_getter(instance)
        return self._wrap_awaitable(async_fn, loop)


class _SyncifyAsyncIterator(Generic[T, P, R]):
    """A descriptor that wraps an async iterator into a generator at bind time."""

    def __init__(
        self,
        iterator_getter: Callable[[T], AsyncItrFn[P, R]],
        loop_getter: Callable[[T], asyncio.AbstractEventLoop],
    ) -> None:

        self.iterator_getter = iterator_getter
        self.loop_getter = loop_getter

    def _wrap_async_iterator(
        self, iterator_fn: AsyncItrFn[P, R], loop: asyncio.AbstractEventLoop
    ) -> Callable[P, Generator[R, None, None]]:

        @wraps(iterator_fn)
        def sync_iterator(*args, **kwargs) -> Generator[R, None, None]:
            async_itr = iterator_fn(*args, **kwargs)
            itr = self._iter_over_async_iterator(async_itr, loop)
            yield from itr

        return sync_iterator

    def __get__(self, instance: T, owner: type[T]):

        iterator_fn = self.iterator_getter(instance)
        loop = self.loop_getter(instance)

        return self._wrap_async_iterator(iterator_fn, loop)

    @staticmethod
    def _iter_over_async_iterator(
        async_iterator: AsyncIterator[R], loop: asyncio.AbstractEventLoop
    ) -> Generator[R, None, None]:
        try:
            while True:
                yield loop.run_until_complete(anext(async_iterator))
        except StopAsyncIteration:
            pass


class _AinvokeProtocol(Protocol[P, R]):

    def ainvoke(self, *args: P.args, **kwargs: P.kwargs) -> Awaitable[R]: ...


class _AstreamProtocol(Protocol[P, R]):

    def astream(self, *args: P.args, **kwargs: P.kwargs) -> AsyncIterator[R]: ...


AinvokeP = ParamSpec("AinvokeP")
AinvokeR = TypeVar("AinvokeR", covariant=True)
AstreamP = ParamSpec("AstreamP")
AstreamR = TypeVar("AstreamR", covariant=True)


class _RunnableProtocol(
    _AinvokeProtocol[AinvokeP, AinvokeR],
    _AstreamProtocol[AstreamP, AstreamR],
    Protocol[AinvokeP, AinvokeR, AstreamP, AstreamR],
):
    """classes that provide ainvoke and astream methods, like langchain runnables"""

    pass


class AsyncRunner(Generic[AinvokeP, AinvokeR, AstreamP, AstreamR]):
    """Run runnable ainvoke and astream with a loop."""

    def _get_ainvoke(self):
        return self.runnable.ainvoke

    def _get_astream(self):
        return self.runnable.astream

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        return self.loop

    ainvoke = _SyncifyAwaitable(_get_ainvoke, _get_loop)
    astream = _SyncifyAsyncIterator(_get_astream, _get_loop)

    def __init__(
        self,
        runnable: _RunnableProtocol[AinvokeP, AinvokeR, AstreamP, AstreamR],
    ) -> None:

        self.runnable = runnable
        self.loop = asyncio.get_event_loop()
